/**
 * Doctor-facing segmentation review states.
 *
 * These labels describe the stored candidate. They do not assign FDI,
 * invent anatomy, or promote doctor review to clinical verification.
 */

import type { SegmentationInstance, SegmentationState } from "@alignerstudio/contracts";
import { reviewIdentity } from "./fv03Review";

export const SEGMENTATION_WORKSPACE_STATES = [
  "NO_SEGMENTATION_CANDIDATE",
  "ENVIRONMENT_BLOCKED",
  "REAL_SEGMENTATION_AVAILABLE",
  "DOCTOR_MODIFIED",
  "REQUIRES_REVIEW",
] as const;

export type SegmentationWorkspaceState = (typeof SEGMENTATION_WORKSPACE_STATES)[number];

export const SEGMENTATION_UNAVAILABLE_TITLE = "SEGMENTATION UNAVAILABLE";
export const SEGMENTATION_UNAVAILABLE_BODY = "Segmentation cannot run on this machine.";
export const SEGMENTATION_UNAVAILABLE_SCAN =
  "When scan bytes are loaded in this browser session, the imported scan stays in the viewport.";
export const SEGMENTATION_UNAVAILABLE_STATUS = "Environment blocked · Not a zero-tooth result";

export const NO_CANDIDATE_TITLE = "NO SEGMENTATION CANDIDATE";
export const NO_CANDIDATE_BODY = "No segmentation result is stored for this arch.";
export const NO_CANDIDATE_SCAN =
  "When scan bytes are loaded in this browser session, the imported scan stays in the viewport.";

const NOT_FDI_SENTENCE = "A model class is not FDI.";

export interface SegmentationTechnicalDetails {
  runId: string;
  sourceSha: string;
  preparedSha: string;
  executionOrigin: string;
  backend: string;
  truth: string;
  snapshotHash: string;
  blocker: string;
  surfaceStatus: string;
  boundaryStatus: string;
  boundaryBlocker: string;
}

export interface SegmentationReviewRow {
  id: string;
  label: string;
  modelClass: string;
  reviewLabel: string;
  identityLabel: string;
  verificationLabel: string;
  geometryLabel: string;
  visualLabel: string | null;
  identityTruth: string;
}

export interface SegmentationReviewPresentation {
  state: SegmentationWorkspaceState;
  hasCandidate: boolean;
  instanceCount: number;
  reviewCount: number;
  workflowStep: "review" | "correct" | "verify";
  chips: readonly string[];
  rows: readonly SegmentationReviewRow[];
  selectedId: string | null;
  selectedIdentity: string | null;
  selectedNotFdi: string | null;
  selectedVisualLabel: string | null;
  selectedVerification: string | null;
  boundaryStatus: string;
  boundaryBlocker: string;
  staleDownstream: readonly string[];
  technical: SegmentationTechnicalDetails;
  summary: string;
}

interface RunLike {
  run_id?: string;
  source_sha256?: string | null;
  prepared_sha256?: string | null;
  execution_origin?: string | null;
  status?: string | null;
  backend?: { name?: string; model_sha256?: string | null } | string | null;
}

type SegmentationLike = SegmentationState & {
  active_run_id?: string | null;
  capability_state?: string | null;
  runs?: RunLike[];
  review?: SegmentationState["review"] & {
    model_snapshot_hash?: string | null;
  };
};

export function segmentationEnvironmentBlocked(
  segmentation: SegmentationState | null | undefined,
  reviewKind: string | null | undefined,
): boolean {
  if (reviewKind === "blocked_by_environment") return true;
  const record = segmentation as SegmentationLike | null | undefined;
  const capability = record?.capability_state ?? record?.availability ?? "";
  if (capability === "ENVIRONMENT_BLOCKED" || capability === "blocked_by_environment") return true;
  return record?.active_run?.status === "blocked";
}

export function classifySegmentationWorkspace(input: {
  instances: readonly Pick<SegmentationInstance, "review_state" | "truth_state">[];
  environmentBlocked: boolean;
}): SegmentationWorkspaceState {
  if (input.instances.length === 0) {
    return input.environmentBlocked ? "ENVIRONMENT_BLOCKED" : "NO_SEGMENTATION_CANDIDATE";
  }
  const modified = input.instances.some(
    (instance) =>
      instance.review_state === "DOCTOR_MODIFIED" ||
      instance.review_state === "DOCTOR_REJECTED" ||
      instance.truth_state === "PROPOSED" ||
      instance.truth_state === "INVALID",
  );
  if (modified) return "DOCTOR_MODIFIED";
  const needsReview = input.instances.some((instance) => instance.review_state !== "DOCTOR_ACCEPTED");
  return needsReview ? "REQUIRES_REVIEW" : "REAL_SEGMENTATION_AVAILABLE";
}

export function reviewCountFor(
  instances: readonly Pick<SegmentationInstance, "review_state">[],
): number {
  return instances.filter((instance) => instance.review_state !== "DOCTOR_ACCEPTED").length;
}

export function segmentationWorkflowStep(
  state: SegmentationWorkspaceState,
  pendingReview: number,
): "review" | "correct" | "verify" {
  if (state === "NO_SEGMENTATION_CANDIDATE" || state === "ENVIRONMENT_BLOCKED") return "review";
  if (pendingReview === 0) return "verify";
  if (state === "DOCTOR_MODIFIED") return "correct";
  return "review";
}

export function instanceDisplayId(instanceId: string): string {
  if (!/^\d+$/.test(instanceId) || instanceId === "0") return instanceId;
  return instanceId.padStart(2, "0");
}

export function reviewRowLabel(reviewState?: string | null): string {
  switch (reviewState) {
    case "DOCTOR_ACCEPTED":
      return "Accepted";
    case "DOCTOR_MODIFIED":
      return "Modified";
    case "DOCTOR_REJECTED":
      return "Rejected";
    case "MODEL_PREDICTION":
    case "REQUIRES_REVIEW":
    default:
      return "Review";
  }
}

export function identityRowLabel(mapping?: string | null): string {
  if (!mapping || mapping === "NOT_ESTABLISHED") return "Unassigned";
  return "Assigned";
}

export function verificationRowLabel(instance: SegmentationInstance): string {
  return reviewIdentity(instance).verificationState.replaceAll("_", " ");
}

export function geometryRowLabel(instance: SegmentationInstance): string {
  const geometry = (instance as { geometry_ref?: { point_indices?: number[]; face_indices?: number[] } })
    .geometry_ref;
  if (geometry?.point_indices?.length) return "Point partition";
  if (geometry?.face_indices?.length) return "Face partition";
  return "NOT_AVAILABLE";
}

export function statusChips(
  instances: readonly Pick<
    SegmentationInstance,
    "review_state" | "model_class_mapping" | "missing_explicit" | "doctor_authored_identity"
  >[],
): string[] {
  const chips: string[] = ["EXPERIMENTAL SEGMENTATION"];
  if (instances.length > 0) {
    chips.push(`${instances.length} INSTANCES`);
  }
  if (instances.some((instance) => instance.review_state === "MODEL_PREDICTION")) {
    chips.push("MODEL PREDICTION");
  }
  if (instances.some((instance) => instance.review_state === "DOCTOR_MODIFIED")) {
    chips.push("DOCTOR MODIFIED");
  }
  if (instances.some((instance) => instance.review_state !== "DOCTOR_ACCEPTED")) {
    chips.push("REQUIRES REVIEW");
  }
  chips.push("NO FDI ASSIGNED");
  if (instances.some((instance) => instance.missing_explicit === true)) {
    chips.push("DOCTOR MISSING");
  }
  if (
    instances.some(
      (instance) =>
        !instance.doctor_authored_identity?.label &&
        identityRowLabel(instance.model_class_mapping) === "Unassigned",
    )
  ) {
    chips.push("IDENTITY UNASSIGNED");
  }
  return chips;
}

export function nextMergePartner(
  instances: readonly SegmentationInstance[],
  selectedId: string | null,
): SegmentationInstance | null {
  if (!selectedId) return null;
  const index = instances.findIndex((instance) => instance.instance_id === selectedId);
  if (index < 0) return null;
  const eligible = (instance: SegmentationInstance) =>
    instance.instance_id !== selectedId && instance.review_state !== "DOCTOR_REJECTED";
  return (
    instances.slice(index + 1).find(eligible) ?? instances.slice(0, index).find(eligible) ?? null
  );
}

function recorded(value?: string | null): string {
  const text = value?.trim();
  return text ? text : "not recorded";
}

function activeRun(segmentation: SegmentationLike | null | undefined): RunLike | null {
  if (!segmentation) return null;
  if (segmentation.active_run) return segmentation.active_run;
  const runId = segmentation.active_run_id ?? segmentation.review?.run_id;
  const runs = segmentation.runs ?? [];
  const fromRuns = runs.find((run) => run.run_id === runId) ?? runs[0] ?? null;
  if (fromRuns) return fromRuns;
  // Projected TreatmentSession reviews store SHAs on the segmentation object.
  const projected = segmentation as SegmentationLike & {
    source_sha256?: string | null;
    prepared_sha256?: string | null;
  };
  if (runId || projected.source_sha256 || projected.prepared_sha256) {
    return {
      run_id: runId ?? undefined,
      source_sha256: projected.source_sha256,
      prepared_sha256: projected.prepared_sha256,
      execution_origin: "validated_real_case",
      backend: { name: "ToothInstanceNet" },
    };
  }
  return null;
}

function backendLabel(run: RunLike | null): string {
  const backend = run?.backend;
  if (!backend) return "not recorded";
  if (typeof backend === "string") return backend;
  return recorded(backend.name);
}

export function buildSegmentationReviewPresentation(input: {
  segmentation?: SegmentationState | null;
  sourceSha?: string | null;
  preparedSha?: string | null;
  selectedInstanceId?: string | null;
  environmentBlocked?: boolean;
}): SegmentationReviewPresentation {
  const segmentation = (input.segmentation ?? null) as SegmentationLike | null;
  const instances = segmentation?.review?.instances ?? [];
  const environmentBlocked = input.environmentBlocked === true;
  const state = classifySegmentationWorkspace({ instances, environmentBlocked });
  const reviewCount = reviewCountFor(instances);
  const selected =
    instances.find((instance) => instance.instance_id === input.selectedInstanceId) ?? null;
  const run = activeRun(segmentation);
  const notFdiInTruth = selected ? "" : ` ${NOT_FDI_SENTENCE}`;
  const boundary = segmentation?.review?.boundary_correction;
  const boundaryStatus = recorded(boundary?.status ?? "NOT_AVAILABLE");
  const boundaryBlocker = recorded(
    boundary?.technical_blocker ??
      "prepared_mesh_face_map_absent; point partition is not a prepared-mesh face map",
  );
  const freshness = segmentation?.review?.downstream_freshness ?? {};
  const staleDownstream = Object.entries(freshness)
    .filter(([, value]) => value?.status === "STALE")
    .map(([name]) => name);
  const selectedIdentity = selected ? reviewIdentity(selected) : null;
  return {
    state,
    hasCandidate: instances.length > 0,
    instanceCount: instances.length,
    reviewCount,
    workflowStep: segmentationWorkflowStep(state, reviewCount),
    chips: statusChips(instances),
    rows: instances.map((instance) => {
      const identity = reviewIdentity(instance);
      return {
        id: instance.instance_id,
        label: instanceDisplayId(instance.instance_id),
        modelClass:
          instance.raw_model_class == null ? "Class —" : `Class ${instance.raw_model_class}`,
        reviewLabel: reviewRowLabel(instance.review_state),
        identityLabel: identity.doctorAuthoredLabel
          ? `Doctor-authored ${identity.doctorAuthoredLabel}`
          : identity.missingStatus === "EXPLICIT"
            ? "Doctor-authored missing"
            : identityRowLabel(instance.model_class_mapping),
        verificationLabel: identity.verificationState.replaceAll("_", " "),
        geometryLabel: geometryRowLabel(instance),
        visualLabel: identity.visualLabel,
        identityTruth: identity.doctorAuthoredTruth,
      };
    }),
    selectedId: selected?.instance_id ?? null,
    selectedIdentity: selected
      ? `${instanceDisplayId(selected.instance_id)} · ${
          selected.raw_model_class == null ? "Class —" : `Class ${selected.raw_model_class}`
        } · ${selectedIdentity?.display}`
      : null,
    selectedNotFdi:
      selected && selected.raw_model_class != null
        ? `Model class ${selected.raw_model_class} is not FDI.`
        : selected
          ? NOT_FDI_SENTENCE
          : null,
    selectedVisualLabel: selectedIdentity?.visualLabel ?? null,
    selectedVerification: selectedIdentity?.verificationState.replaceAll("_", " ") ?? null,
    boundaryStatus,
    boundaryBlocker,
    staleDownstream,
    technical: {
      runId: recorded(run?.run_id ?? segmentation?.review?.run_id),
      sourceSha: recorded(input.sourceSha ?? run?.source_sha256),
      preparedSha: recorded(input.preparedSha ?? run?.prepared_sha256),
      executionOrigin: recorded(run?.execution_origin),
      backend: backendLabel(run),
      truth: `Semantic identity ${recorded(segmentation?.semantic_identity === undefined ? "NOT_ESTABLISHED" : segmentation.semantic_identity)}. Model snapshot immutable. Doctor acceptance is not clinical verification.${notFdiInTruth}`,
      snapshotHash: recorded(segmentation?.review?.model_snapshot_hash),
      blocker: recorded(segmentation?.active_run?.blocker?.message),
      surfaceStatus:
        segmentation?.review?.deterministic_validation?.surface_geometry ?? "NOT_AVAILABLE",
      boundaryStatus,
      boundaryBlocker,
    },
    summary:
      instances.length === 0
        ? ""
        : `Segmentation Review · ${instances.length} tooth instances · Identity requires review · No FDI assigned · ${reviewCount} still need review`,
  };
}
