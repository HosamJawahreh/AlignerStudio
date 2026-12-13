/**
 * Scan-first Case Intake and Analysis decisions.
 * Presentation only. Does not invent segmentation, FDI, or clinical readiness.
 */

import type { SceneLayerRegistry } from "@alignerstudio/types";
import type { ReviewStage } from "../review/types";
import {
  NO_CANDIDATE_BODY,
  NO_CANDIDATE_SCAN,
  NO_CANDIDATE_TITLE,
  SEGMENTATION_UNAVAILABLE_BODY,
  SEGMENTATION_UNAVAILABLE_SCAN,
  SEGMENTATION_UNAVAILABLE_TITLE,
} from "./segmentationReviewUx";
import { createDentalSceneGraph, type DentalSceneGraph, type SceneArch } from "./sceneGraph";
import type { CameraCommand } from "../interaction/model";

export type ScanWorkspaceId = "case-intake" | "analysis";

export function isScanWorkspace(workspace: string): workspace is ScanWorkspaceId {
  return workspace === "case-intake" || workspace === "analysis";
}

/** Empty stage so the viewer can show imported scans without a segmentation result. */
export function importedScanStage(): ReviewStage {
  return {
    index: 0,
    stageId: "imported-scan",
    label: "Imported scans",
    teeth: [],
    validationStatus: "unavailable",
    collisionCount: 0,
    proximityCount: 0,
    contactCount: 0,
    warnings: ["Imported scan geometry. Not a segmentation result."],
    provenance: "real",
    fixture: false,
    metadata: { role: "imported-scan", segmentation: "none" },
  };
}

export function hasImportedScan(
  scans: Partial<Record<SceneArch, ArrayBuffer>>,
): boolean {
  return Boolean(scans.upper || scans.lower);
}

export function resolveWorkspaceSceneGraph(input: {
  workspace: string;
  activeReviewStage: ReviewStage | null;
  originalScans: Partial<Record<SceneArch, ArrayBuffer>>;
  layers: SceneLayerRegistry;
  realGingiva?: DentalSceneGraph["realGingiva"];
  presentationBases?: DentalSceneGraph["presentationBases"];
  showPresentationBase?: boolean;
  preparedPresentationScans?: DentalSceneGraph["preparedPresentationScans"];
  showPreparedPresentationBase?: boolean;
  preparedBaseKeepsGingiva?: boolean;
}): DentalSceneGraph | null {
  if (input.activeReviewStage) {
    return createDentalSceneGraph(
      input.activeReviewStage,
      input.originalScans,
      input.layers,
      input.realGingiva,
      input.presentationBases,
      input.showPresentationBase,
      input.preparedPresentationScans,
      input.showPreparedPresentationBase,
      input.preparedBaseKeepsGingiva,
    );
  }
  if (isScanWorkspace(input.workspace) && hasImportedScan(input.originalScans)) {
    return createDentalSceneGraph(importedScanStage(), input.originalScans, input.layers);
  }
  return null;
}

/** Opaque imported scan when this workspace has no segmented tooth surfaces. */
export function importedScanIsPrimary(input: {
  workspace: string;
  toothCount: number;
  hasScan: boolean;
}): boolean {
  return isScanWorkspace(input.workspace) && input.hasScan && input.toothCount === 0;
}

export function revealImportedScan(input: {
  workspace: string;
  hasScan: boolean;
}): boolean {
  return isScanWorkspace(input.workspace) && input.hasScan;
}

/** Full-screen wait covers later stages. Intake and Analysis stay on the scan. */
export function loadingCoversWorkspace(workspace: string): boolean {
  return !isScanWorkspace(workspace);
}

export function archVisibility(mode: "both" | "upper" | "lower"): {
  upper: boolean;
  lower: boolean;
} {
  if (mode === "upper") return { upper: true, lower: false };
  if (mode === "lower") return { upper: false, lower: true };
  return { upper: true, lower: true };
}

export function fitAllCommand(): CameraCommand {
  return { type: "fit-case" };
}

export type ScanWorkflowPhase =
  | "create"
  | "import"
  | "analyze"
  | "analyzing"
  | "review"
  | "unavailable"
  | "retry";

export interface ScanWorkflowPresentation {
  phase: ScanWorkflowPhase;
  /** Doctor-facing state. This is not a claim that segmentation exists. */
  step: string;
  /** Null when the state is informational and must not look like a review action. */
  actionLabel: string | null;
}

/**
 * Header and primary action share this label.
 * `not_run` is Analyze, not Review segmentation.
 */
export function presentScanWorkflow(input: {
  hasCase: boolean;
  scansReady: boolean;
  segmentationKind: string | null;
  processing: boolean;
  segmentedToothCount: number;
}): ScanWorkflowPresentation {
  if (input.processing) {
    return { phase: "analyzing", step: "Analyzing", actionLabel: null };
  }
  if (!input.hasCase) {
    return { phase: "create", step: "Create Case", actionLabel: "Create Case" };
  }
  if (!input.scansReady) {
    return { phase: "import", step: "Scans", actionLabel: null };
  }
  const kind = input.segmentationKind;
  if (kind === "blocked_by_environment" || kind === "not_available") {
    return { phase: "unavailable", step: "Segmentation unavailable", actionLabel: null };
  }
  if (kind === "failed") {
    return { phase: "retry", step: "Segmentation unavailable", actionLabel: "Retry segmentation" };
  }
  if (
    input.segmentedToothCount > 0 &&
    (kind === "real_model_inference" || kind === "requires_review" || kind === "fixture_test_only")
  ) {
    return { phase: "review", step: "Verify Teeth", actionLabel: "Verify Teeth" };
  }
  return { phase: "analyze", step: "Segment", actionLabel: "Segment Teeth" };
}

/** Header label for Case Intake and Analysis. Later stages keep the canonical label. */
export function scanHeaderActionLabel(
  phase: ScanWorkflowPresentation,
  canonicalLabel: string | null,
): string | null {
  if (phase.phase === "analyzing" || phase.phase === "unavailable") return null;
  if (phase.phase === "analyze" || phase.phase === "review" || phase.phase === "retry") {
    return phase.actionLabel;
  }
  return canonicalLabel;
}

export function treatmentSetupAllowed(kind: string | null | undefined): boolean {
  return (
    kind === "real_model_inference" ||
    kind === "requires_review" ||
    kind === "fixture_test_only"
  );
}

export function analysisStatusCopy(environmentBlocked: boolean): {
  title: string;
  body: string;
  scan: string;
} {
  if (environmentBlocked) {
    return {
      title: SEGMENTATION_UNAVAILABLE_TITLE,
      body: SEGMENTATION_UNAVAILABLE_BODY,
      scan: SEGMENTATION_UNAVAILABLE_SCAN,
    };
  }
  return {
    title: NO_CANDIDATE_TITLE,
    body: NO_CANDIDATE_BODY,
    scan: NO_CANDIDATE_SCAN,
  };
}
