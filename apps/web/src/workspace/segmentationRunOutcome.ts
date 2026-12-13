/**
 * Doctor-facing outcome of one Run Segmentation request (both arches).
 * Fail-closed: any arch that failed, is unavailable, or returned no tooth
 * instances blocks Adjust/Verify. Raw runtime text stays in Technical Mode.
 */

import type { PipelineDiagnostic } from "../api/client";

export const DOCTOR_SEGMENTATION_FAILED_MESSAGE =
  "Segmentation could not be completed on this workstation.";

export const DOCTOR_SEGMENTATION_FAILED_STATUS =
  "Segmentation could not be completed on this workstation. No teeth were created. Run Segmentation to try again.";

export const DOCTOR_SEGMENTATION_BLOCKED_MESSAGE =
  "Segmentation is unavailable on this workstation. No fixture or demo anatomy was used.";

export const DOCTOR_SEGMENTATION_UNAVAILABLE_MESSAGE =
  "Segmentation is unavailable for this case. No fixture or demo anatomy was used.";

export type SegmentationArch = "upper" | "lower";

export interface ArchSegmentationStatus {
  ok: boolean;
  unavailable: boolean;
  retryable: boolean;
  message: string;
}

export type SegmentationRunOutcome =
  | { kind: "succeeded" }
  | {
      kind: "blocked_by_environment" | "model_unavailable" | "failed";
      message: string;
      failedArches: SegmentationArch[];
      retryable: boolean;
      reasons: Record<SegmentationArch, string | null>;
    };

function archInstanceCount(diagnostic: PipelineDiagnostic): number {
  return Math.max(diagnostic.tooth_instances?.length ?? 0, diagnostic.tooth_instance_count ?? 0);
}

const UNAVAILABLE_MESSAGE =
  "Tooth segmentation cannot run on this workstation. The prepared scan was not changed.";
const FAILED_MESSAGE = "The teeth could not be separated. The prepared scan was not changed.";

export function archSegmentationStatus(diagnostic: PipelineDiagnostic): ArchSegmentationStatus {
  const unavailable =
    diagnostic.doctor_status === "unavailable" ||
    diagnostic.state === "model_unavailable" ||
    diagnostic.state === "blocked_by_environment" ||
    diagnostic.segmentation_truth_state === "blocked_by_environment" ||
    diagnostic.segmentation_truth_state === "not_available";
  const failed =
    unavailable ||
    diagnostic.state === "segmentation_failed" ||
    diagnostic.segmentation_truth_state === "failed" ||
    archInstanceCount(diagnostic) === 0;
  const message = diagnostic.doctor_message?.trim() || (unavailable ? UNAVAILABLE_MESSAGE : FAILED_MESSAGE);
  return {
    ok: !failed,
    unavailable,
    retryable: failed && !unavailable && diagnostic.retry_available !== false,
    message,
  };
}

export function archFailed(diagnostic: PipelineDiagnostic): boolean {
  return !archSegmentationStatus(diagnostic).ok;
}

export function classifySegmentationRun(
  upper: PipelineDiagnostic,
  lower: PipelineDiagnostic,
): SegmentationRunOutcome {
  const status = { upper: archSegmentationStatus(upper), lower: archSegmentationStatus(lower) };
  if (status.upper.ok && status.lower.ok) return { kind: "succeeded" };
  const failedArches = (["upper", "lower"] as const).filter((arch) => !status[arch].ok);
  const reasons = {
    upper: status.upper.ok ? null : status.upper.message,
    lower: status.lower.ok ? null : status.lower.message,
  };
  const retryable = failedArches.some((arch) => status[arch].retryable);
  const unavailable = failedArches.every((arch) => status[arch].unavailable);
  if (unavailable && failedArches.length === 2) {
    const kind = [upper, lower].some((item) => item.state === "blocked_by_environment")
      ? "blocked_by_environment"
      : "model_unavailable";
    return {
      kind,
      message:
        kind === "blocked_by_environment"
          ? DOCTOR_SEGMENTATION_BLOCKED_MESSAGE
          : DOCTOR_SEGMENTATION_UNAVAILABLE_MESSAGE,
      failedArches,
      retryable: false,
      reasons,
    };
  }
  return {
    kind: "failed",
    message: DOCTOR_SEGMENTATION_FAILED_MESSAGE,
    failedArches,
    retryable,
    reasons,
  };
}

/**
 * Diagnostic to store after a failed run: keeps the server's failure text for
 * Technical Mode but carries no tooth instances, so no review stage is built.
 */
export function failClosedDiagnostic(
  merged: PipelineDiagnostic,
  upper: PipelineDiagnostic,
  lower: PipelineDiagnostic,
): PipelineDiagnostic {
  return {
    ...merged,
    state: "segmentation_failed",
    segmentation_truth_state: "failed",
    tooth_instances: [],
    tooth_instance_count: 0,
    identified_teeth: 0,
    uncertain_teeth: 0,
    unidentified_teeth: 0,
    fdi_assignments: [],
    failures: [...upper.failures, ...lower.failures],
    runtime_blocker: upper.runtime_blocker ?? lower.runtime_blocker ?? null,
  };
}
