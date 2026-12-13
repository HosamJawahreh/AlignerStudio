"""
R12 — True dental reconstruction engine (presentation-only).

Two-stage architecture:
  1. Source-constrained crown augmentation (reliable core + constrained growth)
  2. Gingival arch scaffold / ordered cage from cervical loops

Clinical source geometry is never mutated. Outputs are PRESENTATION_ONLY.
"""

from engines.reconstruction.true_reconstruction.pipeline import (
    METHOD,
    METHOD_VERSION,
    ReconstructionMode,
    reconstruct_arch_true,
)

__all__ = [
    "METHOD",
    "METHOD_VERSION",
    "ReconstructionMode",
    "reconstruct_arch_true",
]
