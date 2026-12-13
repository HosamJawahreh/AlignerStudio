/**
 * Screen 2 — the minimum clinical handoff flow.
 * Prepare Scans → Segmentation → Screen 3
 *
 * Rebuild and Verify are presentation/review stages, not a prerequisite for opening treatment.
 * Refinement comes from the prepared scan and is bound to the same segmentation result.
 */

export type SegmentWorkspaceStepId =
  "edit-scans" | "auto-segmentation" | "reconstruction" | "verify";

export interface SegmentWorkspaceStep {
  id: SegmentWorkspaceStepId;
  label: string;
}

/** Doctor Mode local transport — never expose engineering step names. */
export const SEGMENT_WORKSPACE_STEPS: readonly SegmentWorkspaceStep[] = [
  { id: "edit-scans", label: "Prepare Scans" },
  { id: "auto-segmentation", label: "Segmentation" },
] as const;

export function segmentStepIndex(id: SegmentWorkspaceStepId): number {
  return SEGMENT_WORKSPACE_STEPS.findIndex((step) => step.id === id);
}

export function nextSegmentStep(id: SegmentWorkspaceStepId): SegmentWorkspaceStepId | null {
  const index = segmentStepIndex(id);
  if (index < 0 || index >= SEGMENT_WORKSPACE_STEPS.length - 1) return null;
  return SEGMENT_WORKSPACE_STEPS[index + 1]!.id;
}

export function previousSegmentStep(id: SegmentWorkspaceStepId): SegmentWorkspaceStepId | null {
  const index = segmentStepIndex(id);
  if (index <= 0) return null;
  return SEGMENT_WORKSPACE_STEPS[index - 1]!.id;
}

/**
 * Steps framed like Prepare Scans (camera distance only, never geometry), so the model keeps one
 * on-screen scale from Prepare Scans through Segmentation, Rebuild Scans and Verify Teeth.
 */
export function usesScanFraming(id: SegmentWorkspaceStepId): boolean {
  return id === "auto-segmentation";
}

/**
 * Steps that show the segmented teeth in scan context with the review presentation (ivory
 * enamel and coral gingiva), so materials never jump between steps.
 */
export function usesSegmentReviewPresentation(id: SegmentWorkspaceStepId): boolean {
  return id === "auto-segmentation";
}

/**
 * Real completion per step. A step is checked only when its own deterministic result is valid for
 * the current inputs, never because the doctor moved past it.
 */
export interface SegmentStepCompletion {
  prepared: boolean;
  segmented: boolean;
  /** Deprecated compatibility fields for restored legacy cases. */
  rebuilt?: boolean;
  accepted?: boolean;
}

/**
 * Step to show after a refresh or reopen. The remembered step is kept as-is.
 * Completion never moves it forward and never marks a later step done.
 */
export function screen2ReopenView(
  remembered: SegmentWorkspaceStepId | null | undefined,
  completion: SegmentStepCompletion,
): { step: SegmentWorkspaceStepId; completed: SegmentWorkspaceStepId[] } {
  const rememberedStep = coerceSegmentStep(remembered);
  return {
    step: rememberedStep,
    completed: completedSegmentSteps(completion),
  };
}

export function completedSegmentSteps(completion: SegmentStepCompletion): SegmentWorkspaceStepId[] {
  const done: SegmentWorkspaceStepId[] = [];
  if (completion.prepared) done.push("edit-scans");
  // Each step depends on the one before it. Rebuild/Verify are no longer Screen 2 gates.
  if (completion.prepared && completion.segmented) done.push("auto-segmentation");
  return done;
}

/**
 * Map legacy ids onto Screen 2 steps. The retired marker step lands on Segmentation; the retired
 * boundary-editing step lands on Rebuild Scans.
 */
export function coerceSegmentStep(id: string | null | undefined): SegmentWorkspaceStepId {
  if (id === "markers" || id === "add-markers") return "auto-segmentation";
  if (id === "segment") return "auto-segmentation";
  if (id === "adjust" || id === "adjust-boundaries") return "auto-segmentation";
  if (id === "reconstruction" || id === "verify") return "auto-segmentation";
  if (id === "edit-scans" || id === "auto-segmentation") return id;
  return "edit-scans";
}
