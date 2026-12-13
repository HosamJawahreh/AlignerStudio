"""Engineering movement bounds for FV-04.

These limits are preferences on stored movement numbers. They are not
clinical axes, biological constants, or occlusion rules.
"""

from __future__ import annotations

from dataclasses import dataclass

from domain.treatment_plan.setup import ToothMovement

TRANSLATION_FIELDS = (
    "translation_x",
    "translation_y",
    "translation_z",
    "intrusion",
    "extrusion",
)
ROTATION_FIELDS = ("rotation", "tip", "torque", "angulation")
_EPSILON = 1e-9


@dataclass(frozen=True)
class GeometricBounds:
    """Absolute per-component limits. ``clinical`` must stay false."""

    max_abs_translation: float | None = None
    max_abs_rotation_degrees: float | None = None
    clinical: bool = False

    def __post_init__(self) -> None:
        if self.clinical:
            raise ValueError("Geometric bounds are not clinical constraints")
        for name, value in (
            ("max_abs_translation", self.max_abs_translation),
            ("max_abs_rotation_degrees", self.max_abs_rotation_degrees),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be zero or positive")

    @property
    def configured(self) -> bool:
        return self.max_abs_translation is not None or self.max_abs_rotation_degrees is not None


def evaluate_geometric_bounds(
    movement: ToothMovement,
    bounds: GeometricBounds | None,
) -> tuple[str, tuple[str, ...]]:
    """Return ``not_configured``, ``configured``, or ``violating`` plus field names."""
    if bounds is None or not bounds.configured:
        return "not_configured", ()
    exceeded: list[str] = []
    if bounds.max_abs_translation is not None:
        limit = bounds.max_abs_translation
        for field in TRANSLATION_FIELDS:
            if abs(getattr(movement, field)) > limit + _EPSILON:
                exceeded.append(field)
    if bounds.max_abs_rotation_degrees is not None:
        limit = bounds.max_abs_rotation_degrees
        for field in ROTATION_FIELDS:
            if abs(getattr(movement, field)) > limit + _EPSILON:
                exceeded.append(field)
    if exceeded:
        return "violating", tuple(exceeded)
    return "configured", ()
