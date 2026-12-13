/**
 * Verify Teeth presentation binding — prefer rebuilt per-tooth surfaces.
 * Never let ORIGINAL_SOURCE_LABELED hide ivory presentation teeth on Verify.
 */

import type { ReconstructionPhase, ReconstructionPresentationPayload } from "./reconstructionPresentation";
import type { VerifyCompositionSpec } from "./verifyPresentationComposition";

export function isVerifyPresentationPhase(phase: ReconstructionPhase | string | null | undefined): boolean {
  return phase === "VERIFY" || phase === "REBUILT" || phase === "REBUILT_WITHOUT_BASE";
}

/**
 * Labeled arch surfaces are for SEGMENTED / Adjust review.
 * On Verify/REBUILT with per-tooth presentation meshes, suppress labeled binding.
 */
export function labeledSourceForViewer(
  presentation: ReconstructionPresentationPayload | null | undefined,
  phase: ReconstructionPhase | string | null | undefined,
  composition?: VerifyCompositionSpec | null,
): ReconstructionPresentationPayload["labeled_source"] | null {
  if (composition && !composition.showLabeledSource) return null;
  if (!presentation?.labeled_source?.length) return null;
  if (presentation.segmentation_surface_mode !== "ORIGINAL_SOURCE_LABELED") return null;
  if (isVerifyPresentationPhase(phase) && (presentation.teeth?.length ?? 0) > 0) {
    return null;
  }
  if (presentation.truth_state === "PRESENTATION_ONLY" && (presentation.teeth?.length ?? 0) > 0) {
    return null;
  }
  if (composition?.useClinicalSegmentedTeeth) return null;
  return presentation.labeled_source;
}

/** Doctor Mode: horseshoe rebuild base visible only when composition requests it. */
export function showPresentationBaseOnVerify(composition?: VerifyCompositionSpec | null): boolean {
  return composition?.showRebuildHorseshoeBase === true;
}

export function verifyUsesRebuiltTeeth(
  presentation: ReconstructionPresentationPayload | null | undefined,
  phase: ReconstructionPhase | string | null | undefined,
): boolean {
  return (
    isVerifyPresentationPhase(phase) &&
    (presentation?.teeth?.length ?? 0) > 0 &&
    labeledSourceForViewer(presentation, phase) == null
  );
}
