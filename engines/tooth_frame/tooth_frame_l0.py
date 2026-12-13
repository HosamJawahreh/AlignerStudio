"""Stage-0 tooth frames (``tooth-frame-l0/1``, level ``L0_ARCH_CURVE``).

Per planned tooth: the pivot is the area-weighted crown centroid; ``T`` is the arch-curve
tangent at the tooth's chord parameter (sequence direction), lifted to S and made
orthogonal to the occlusal direction; ``z = occlusal``, ``y = unit(T × superior)`` (facial),
``x = y × z``. Mesial is ``+T`` before the midline (patient right) and ``-T`` after it, and
``m = sign(x · mesial)``. Axes never come from per-tooth PCA; the posterior PC3 comparison
is a diagnostic only. A frame whose tangent is unstable is ``REQUIRES_REVIEW`` and its
tooth must stay LOCKED; there is no acknowledgement mechanism.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from domain.tooth_pose.canonical import crown_binding_sha256, sha256_hex
from domain.tooth_pose.model import (
    FRAME_TOLERANCE,
    PIVOT_TOLERANCE_MM,
    TOOTH_FRAME_METHOD,
    ArchFrame,
    Gate,
    ToothFrame,
)
from engines.tooth_frame.arch_frame import (
    Crown,
    area_weighted_centroid,
    fit_arch_curve,
)

LEVEL = "L0_ARCH_CURVE"
TANGENT_DROP_NEIGHBOUR_MAX_DEG = 10.0
POSTERIOR_PC3_MAX_DEG = 25.0
MIN_TEETH_FOR_TANGENT_GATE = 5

Status = Literal["ESTABLISHED", "REFUSED"]


@dataclass(frozen=True)
class ToothFrameOutcome:
    """``frames`` is empty when refused; ``gates_by_ref`` always lists every evaluated gate."""

    status: Status
    frames: tuple[ToothFrame, ...]
    gates_by_ref: Mapping[str, tuple[Gate, ...]]
    refusal_code: str | None = None
    refused_tooth_refs: tuple[str, ...] = ()


class ToothFrameRefused(ValueError):
    def __init__(self, outcome: ToothFrameOutcome) -> None:
        super().__init__(outcome.refusal_code)
        self.code = outcome.refusal_code
        self.outcome = outcome


def tooth_frame_id(arch_frame_id: str, tooth_ref: str, crown_hash: str) -> str:
    return sha256_hex(
        {
            "method": TOOTH_FRAME_METHOD,
            "arch_frame_id": arch_frame_id,
            "tooth_ref": tooth_ref,
            "crown_binding_sha256": crown_hash,
            "level": LEVEL,
        }
    )


def forced_role(frame: ToothFrame) -> tuple[str, str] | None:
    """Role a frame imposes on its plan tooth: LOCKED while the frame requires review."""
    if frame.status == "REQUIRES_REVIEW":
        return ("LOCKED", "frame_requires_review")
    return None


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / float(np.linalg.norm(vector))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    cosine = float(np.dot(_unit(a), _unit(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _tangent_2d(points_2d: np.ndarray, index: int) -> np.ndarray:
    curve, s = fit_arch_curve(points_2d)
    return np.asarray(curve.derivative(float(s[index])), dtype=np.float64)


def _drop_neighbour_deg(points_2d: np.ndarray, index: int, tangent: np.ndarray) -> float | None:
    """Largest tangent change at ``index`` when an adjacent tooth is removed and the curve refit."""
    if len(points_2d) < MIN_TEETH_FOR_TANGENT_GATE:
        return None
    worst = 0.0
    for neighbour in (index - 1, index + 1):
        if not 0 <= neighbour < len(points_2d):
            continue
        reduced = np.delete(points_2d, neighbour, axis=0)
        shifted = index - 1 if neighbour < index else index
        worst = max(worst, _angle_deg(tangent, _tangent_2d(reduced, shifted)))
    return worst


def _pc3_deg(vertices: np.ndarray, occlusal: np.ndarray) -> float:
    centred = vertices - vertices.mean(axis=0)
    pc3 = np.linalg.eigh(centred.T @ centred)[1][:, 0]
    return math.degrees(math.acos(min(1.0, abs(float(pc3 @ occlusal)))))


def evaluate_tooth_frames(
    arch_frame: ArchFrame,
    crowns: Mapping[str, Crown],
    accepted_fdi: Mapping[str, int] | None = None,
) -> ToothFrameOutcome:
    """Build one L0 frame per planned tooth of ``arch_frame``, in its sequence order.

    ``accepted_fdi`` must be the accepted identity the arch frame was built with (empty when
    none exists); it only supplies quadrants for the identity cross-check.
    """
    accepted = dict(accepted_fdi or {})
    sequence = list(arch_frame.sequence)
    teeth = {item["tooth_ref"]: item for item in arch_frame.evidence["teeth"]}
    if list(teeth) != sequence or not set(sequence) <= set(crowns):
        return ToothFrameOutcome("REFUSED", (), {}, "crown_sequence_mismatch")
    if any(teeth[ref]["accepted_fdi"] != accepted.get(ref) for ref in sequence) or (
        set(accepted) - set(sequence)
    ):
        return ToothFrameOutcome("REFUSED", (), {}, "accepted_fdi_mismatch")

    crown_hashes: dict[str, str] = {}
    pivots: dict[str, np.ndarray] = {}
    for ref in sequence:
        vertices, faces = crowns[ref]
        crown_hashes[ref] = crown_binding_sha256(ref, vertices, faces)
        pivots[ref] = np.asarray(area_weighted_centroid(vertices, faces), dtype=np.float64)
        if crown_hashes[ref] != teeth[ref]["crown_binding_sha256"]:
            return ToothFrameOutcome("REFUSED", (), {}, "crown_binding_mismatch", (ref,))
        stored = np.asarray(teeth[ref]["pivot_mm"], dtype=np.float64)
        if float(np.max(np.abs(pivots[ref] - stored))) > PIVOT_TOLERANCE_MM:
            return ToothFrameOutcome("REFUSED", (), {}, "pivot_mismatch", (ref,))

    occlusal = np.asarray(arch_frame.occlusal, dtype=np.float64)
    superior = np.asarray(arch_frame.superior, dtype=np.float64)
    right = np.asarray(arch_frame.right, dtype=np.float64)
    anterior = np.asarray(arch_frame.anterior, dtype=np.float64)
    midline = int(arch_frame.evidence["midline_sequence_index"])
    points = np.array([pivots[ref] for ref in sequence])
    points_2d = np.stack([points @ right, points @ anterior], axis=1)
    center = points.mean(axis=0)
    right_q, left_q = (1, 2) if arch_frame.arch == "upper" else (4, 3)

    gates_by_ref: dict[str, tuple[Gate, ...]] = {}
    frames: list[ToothFrame] = []
    refusals: list[tuple[str, str]] = []
    for index, ref in enumerate(sequence):
        chord = float(teeth[ref]["chord_parameter"])
        du, dv = arch_frame.curve.derivative(chord)
        lifted = du * right + dv * anterior
        tangent = _unit(lifted - float(lifted @ occlusal) * occlusal)
        z = occlusal
        y = _unit(np.cross(tangent, superior))
        x = np.cross(y, z)
        mesial = tangent if index < midline else -tangent
        m = 1 if float(x @ mesial) > 0.0 else -1

        matrix = np.column_stack((x, y, z))
        error = max(
            float(np.max(np.abs(matrix.T @ matrix - np.eye(3)))),
            abs(float(np.linalg.det(matrix)) - 1.0),
        )
        radial = pivots[ref] - center
        radial = radial - float(radial @ occlusal) * occlusal
        facial_deg = _angle_deg(y, radial)
        gates = [
            Gate("orthonormality", error, FRAME_TOLERANCE, error <= FRAME_TOLERANCE, "refuse"),
            Gate("facial_vs_radial_deg", facial_deg, 90.0, facial_deg < 90.0, "refuse"),
        ]
        fdi = accepted.get(ref)
        quadrant = None if fdi is None else fdi // 10
        if quadrant is not None:
            expected = 1 if quadrant in (1, 3) else -1
            side_ok = (quadrant == right_q) == (index < midline)
            gates.append(
                Gate(
                    "mesial_sign_vs_quadrant",
                    float(m),
                    float(expected),
                    m == expected and side_ok,
                    "refuse",
                )
            )
        drop = _drop_neighbour_deg(points_2d, index, np.array([du, dv]))
        gates.append(
            Gate(
                "tangent_drop_neighbour_deg",
                drop,
                TANGENT_DROP_NEIGHBOUR_MAX_DEG,
                drop is not None and drop <= TANGENT_DROP_NEIGHBOUR_MAX_DEG,
                "requires_review",
            )
        )
        if fdi is not None and fdi % 10 >= 4:
            pc3 = _pc3_deg(np.asarray(crowns[ref][0], dtype=np.float64), occlusal)
            gates.append(
                Gate(
                    "posterior_pc3_vs_occlusal_deg",
                    pc3,
                    POSTERIOR_PC3_MAX_DEG,
                    pc3 <= POSTERIOR_PC3_MAX_DEG,
                    "diagnostic_only",
                )
            )
        gates_by_ref[ref] = tuple(gates)

        failed_refuse = [g.name for g in gates if g.effect == "refuse" and not g.passed]
        if failed_refuse:
            code = {
                "orthonormality": "tooth_frame_not_orthonormal",
                "mesial_sign_vs_quadrant": "tooth_frame_identity_conflict",
                "facial_vs_radial_deg": "tooth_frame_facial_inward",
            }
            refusals.append((ref, code[failed_refuse[0]]))
            continue
        review = any(g.effect == "requires_review" and not g.passed for g in gates)
        frames.append(
            ToothFrame(
                frame_id=tooth_frame_id(arch_frame.arch_frame_id, ref, crown_hashes[ref]),
                tooth_ref=ref,
                arch_frame_id=arch_frame.arch_frame_id,
                level=LEVEL,
                origin_mm=tuple(pivots[ref].tolist()),
                axes=(tuple(x.tolist()), tuple(y.tolist()), tuple(z.tolist())),
                mesial_sign=m,
                quadrant=quadrant,
                status="REQUIRES_REVIEW" if review else "ESTABLISHED",
                gates=tuple(gates),
                crown_binding_sha256=crown_hashes[ref],
            )
        )

    if refusals:
        return ToothFrameOutcome(
            "REFUSED", (), gates_by_ref, refusals[0][1], tuple(ref for ref, _ in refusals)
        )
    return ToothFrameOutcome("ESTABLISHED", tuple(frames), gates_by_ref)


def build_tooth_frames(
    arch_frame: ArchFrame,
    crowns: Mapping[str, Crown],
    accepted_fdi: Mapping[str, int] | None = None,
) -> tuple[ToothFrame, ...]:
    outcome = evaluate_tooth_frames(arch_frame, crowns, accepted_fdi)
    if outcome.status == "REFUSED":
        raise ToothFrameRefused(outcome)
    return outcome.frames
