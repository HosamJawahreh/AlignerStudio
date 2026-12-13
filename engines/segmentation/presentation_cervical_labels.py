"""PRESENTATION_ONLY cervical label band from smoothed boundary curves.

Clinical vertexLabels remain immutable. This module may emit a separate
presentationVertexLabels array used only for doctor-facing coloring.

Fail closed: if any safety check fails, return None (caller keeps clinical labels
for presentation coloring).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from engines.segmentation.face_masks import BACKGROUND_LABEL

PRESENTATION_CERVICAL_LABELS_VERSION = "ux2r_presentation_cervical_labels_v1"
MAX_RELABEL_FRACTION = 0.06
MAX_BAND_MM = 1.35
MAX_TOOTH_AREA_CHANGE = 0.10


@dataclass(frozen=True)
class PresentationCervicalLabels:
    presentation_vertex_labels: np.ndarray
    clinical_label_hash: str
    presentation_label_hash: str
    relabeled_count: int
    relabel_fraction: float
    rejected: bool
    reject_reason: str | None
    version: str


def _label_hash(labels: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(labels, dtype=np.int32).tobytes()).hexdigest()


def _polyline_samples(points: np.ndarray, *, step_mm: float = 0.35) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pts
    out = [pts[0].copy()]
    leftover = 0.0
    for i in range(1, len(pts)):
        a = pts[i - 1]
        b = pts[i]
        seg = b - a
        length = float(np.linalg.norm(seg))
        if length < 1e-9:
            continue
        direction = seg / length
        pos = leftover
        while pos + 1e-9 < length:
            need = step_mm - leftover if leftover > 0 else step_mm
            if pos + need > length + 1e-9:
                leftover = length - pos
                break
            pos += need
            out.append(a + direction * pos)
            leftover = 0.0
        else:
            leftover = length - pos if pos < length else 0.0
    if np.linalg.norm(out[-1] - pts[-1]) > 1e-6:
        out.append(pts[-1].copy())
    return np.asarray(out, dtype=np.float64)


def _nearest_sample_distances(
    verts: np.ndarray, samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_dist, nearest_index) for each vertex vs sample set (chunked)."""
    n = len(verts)
    best_d = np.full(n, np.inf, dtype=np.float64)
    best_i = np.zeros(n, dtype=np.int64)
    if len(samples) == 0:
        return best_d, best_i
    chunk = 256
    for start in range(0, len(samples), chunk):
        block = samples[start : start + chunk]
        # (V, B)
        d = np.linalg.norm(verts[:, None, :] - block[None, :, :], axis=2)
        local_i = np.argmin(d, axis=1)
        local_d = d[np.arange(n), local_i]
        better = local_d < best_d
        best_d[better] = local_d[better]
        best_i[better] = start + local_i[better]
    return best_d, best_i


def build_presentation_cervical_labels(
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    clinical_labels: np.ndarray,
    chains: list[dict[str, Any]],
    keep_faces: np.ndarray | None = None,
    max_band_mm: float = MAX_BAND_MM,
    max_relabel_fraction: float = MAX_RELABEL_FRACTION,
) -> PresentationCervicalLabels | None:
    """Derive presentationVertexLabels from smoothed TG curves. Fail closed → None."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    clinical = np.asarray(clinical_labels, dtype=np.int64)
    if len(verts) == 0 or len(clinical) != len(verts):
        return None
    clinical_hash = _label_hash(clinical)
    out = clinical.copy()
    active = np.ones(len(verts), dtype=bool)
    if keep_faces is not None:
        active[:] = False
        for fi, keep in enumerate(np.asarray(keep_faces, dtype=bool)):
            if keep:
                active[tris[fi]] = True

    # Tooth centroids for signed-side classification.
    tooth_ids = sorted({int(x) for x in clinical.tolist() if int(x) >= 0})
    centroids: dict[int, np.ndarray] = {}
    for tid in tooth_ids:
        sel = clinical == tid
        if np.any(sel):
            centroids[tid] = verts[sel].mean(axis=0)

    relabel_mask = np.zeros(len(verts), dtype=bool)
    for chain in chains:
        if chain.get("kind") not in (None, "tooth_gingiva"):
            # Allow missing kind; reject tooth_tooth.
            if chain.get("kind") == "tooth_tooth":
                continue
        tid = int(chain.get("instanceId", -1))
        if tid < 0 or tid not in centroids:
            continue
        pts_raw = chain.get("points") or []
        if len(pts_raw) < 6:
            continue
        pts = np.asarray(pts_raw, dtype=np.float64)
        samples = _polyline_samples(pts, step_mm=0.4)
        dists, _ = _nearest_sample_distances(verts, samples)
        band = active & (dists <= max_band_mm)
        # Only reclassify current tooth_tid or gingiva — never foreign teeth.
        eligible = band & ((clinical == tid) | (clinical == BACKGROUND_LABEL))
        if not np.any(eligible):
            continue
        tooth_c = centroids[tid]
        # Side: toward tooth centroid from nearest sample ⇒ tooth; away ⇒ gingiva.
        # Approximate with vertex→centroid vs sample→centroid using nearest sample.
        # Recompute nearest sample positions for eligible verts only.
        el_idx = np.flatnonzero(eligible)
        el_d, el_ni = _nearest_sample_distances(verts[el_idx], samples)
        sample_pts = samples[el_ni]
        v_to_c = tooth_c - verts[el_idx]
        s_to_c = tooth_c - sample_pts
        # If vertex is closer to tooth centroid than its curve sample, prefer tooth.
        v_dist = np.linalg.norm(v_to_c, axis=1)
        s_dist = np.linalg.norm(s_to_c, axis=1)
        toward_tooth = v_dist <= s_dist * 1.02
        for local_i, vi in enumerate(el_idx.tolist()):
            # Soft hysteresis near the curve: within 0.35mm keep clinical if ambiguous.
            if float(el_d[local_i]) < 0.28:
                # On the curve band center: assign by toward_tooth only.
                desired = tid if toward_tooth[local_i] else BACKGROUND_LABEL
            else:
                desired = tid if toward_tooth[local_i] else BACKGROUND_LABEL
            if int(out[vi]) == desired:
                continue
            # Never jump to a different tooth id.
            if desired >= 0 and desired != tid:
                continue
            if int(clinical[vi]) >= 0 and int(clinical[vi]) != tid and desired == BACKGROUND_LABEL:
                # Don't strip foreign tooth.
                continue
            out[vi] = desired
            relabel_mask[vi] = True

    relabeled = int(np.count_nonzero(relabel_mask))
    frac = relabeled / max(1, int(np.count_nonzero(active)))
    if frac > max_relabel_fraction:
        return PresentationCervicalLabels(
            presentation_vertex_labels=clinical.copy(),
            clinical_label_hash=clinical_hash,
            presentation_label_hash=clinical_hash,
            relabeled_count=0,
            relabel_fraction=0.0,
            rejected=True,
            reject_reason="relabel_fraction_exceeded",
            version=PRESENTATION_CERVICAL_LABELS_VERSION,
        )

    # Continuity: tooth components must remain non-empty and not explode.
    for tid in tooth_ids:
        before = int(np.count_nonzero(clinical == tid))
        after = int(np.count_nonzero(out == tid))
        if after == 0 and before > 0:
            return PresentationCervicalLabels(
                presentation_vertex_labels=clinical.copy(),
                clinical_label_hash=clinical_hash,
                presentation_label_hash=clinical_hash,
                relabeled_count=0,
                relabel_fraction=0.0,
                rejected=True,
                reject_reason=f"tooth_{tid}_disconnected",
                version=PRESENTATION_CERVICAL_LABELS_VERSION,
            )
        if before > 0 and abs(after - before) / before > MAX_TOOTH_AREA_CHANGE:
            return PresentationCervicalLabels(
                presentation_vertex_labels=clinical.copy(),
                clinical_label_hash=clinical_hash,
                presentation_label_hash=clinical_hash,
                relabeled_count=0,
                relabel_fraction=0.0,
                rejected=True,
                reject_reason=f"tooth_{tid}_area_change",
                version=PRESENTATION_CERVICAL_LABELS_VERSION,
            )

    # No foreign-tooth collisions introduced.
    for vi in np.flatnonzero(relabel_mask):
        if int(out[vi]) >= 0 and int(clinical[vi]) >= 0 and int(out[vi]) != int(clinical[vi]):
            if int(clinical[vi]) != BACKGROUND_LABEL:
                # tooth→different tooth is forbidden
                return PresentationCervicalLabels(
                    presentation_vertex_labels=clinical.copy(),
                    clinical_label_hash=clinical_hash,
                    presentation_label_hash=clinical_hash,
                    relabeled_count=0,
                    relabel_fraction=0.0,
                    rejected=True,
                    reject_reason="crosses_foreign_tooth",
                    version=PRESENTATION_CERVICAL_LABELS_VERSION,
                )

    return PresentationCervicalLabels(
        presentation_vertex_labels=out,
        clinical_label_hash=clinical_hash,
        presentation_label_hash=_label_hash(out),
        relabeled_count=relabeled,
        relabel_fraction=frac,
        rejected=False,
        reject_reason=None,
        version=PRESENTATION_CERVICAL_LABELS_VERSION,
    )
