/**
 * Doctor segmentation review display contract.
 *
 * A seven-class model id is not FDI. Presentation geometry stays out of
 * validation, setup, staging, manufacturing, and export.
 */

export const PRESENTATION_EXCLUDED_FROM = [
  "validation",
  "setup",
  "staging",
  "manufacturing",
  "export",
] as const;

export type PipelineConsumer = (typeof PRESENTATION_EXCLUDED_FROM)[number];

export type DoctorIdentityTruth = "DOCTOR_AUTHORED" | "REQUIRES_REVIEW" | "NOT_AVAILABLE";
export type ToothVerificationState = "PRESENT" | "UNASSIGNED" | "MISSING" | "REQUIRES_REVIEW";

export interface ReviewIdentityInput {
  instance_id: string;
  model_class_mapping?: string | null;
  raw_model_class?: number | null;
  semantic_label?: string | null;
  fdi?: number | null;
  missing_explicit?: boolean;
  verification_state?: string | null;
  doctor_authored_identity?: {
    label?: string | null;
    fdi?: number | null;
    truth_state?: string | null;
  } | null;
}

export interface ReviewIdentity {
  instanceId: string;
  supported: boolean;
  display: string;
  rawModelClass: number | null;
  rawModelClassIsFdi: false;
  /** Model FDI is never established here. Doctor-authored FDI stays on doctorAuthoredLabel. */
  fdi: null;
  missingStatus: "EXPLICIT" | "NOT_AVAILABLE";
  doctorAuthoredLabel: string | null;
  doctorAuthoredTruth: DoctorIdentityTruth;
  verificationState: ToothVerificationState;
  /** Visual overlay text only when doctor identity was actually assigned. */
  visualLabel: string | null;
}

export function resolveVerificationState(instance: ReviewIdentityInput): ToothVerificationState {
  if (instance.missing_explicit === true) return "MISSING";
  if (instance.doctor_authored_identity?.label || instance.doctor_authored_identity?.fdi != null) {
    return "PRESENT";
  }
  const authored = (instance.verification_state ?? "").toUpperCase();
  if (
    authored === "PRESENT" ||
    authored === "UNASSIGNED" ||
    authored === "MISSING" ||
    authored === "REQUIRES_REVIEW"
  ) {
    return authored;
  }
  return "UNASSIGNED";
}

export function reviewIdentity(instance: ReviewIdentityInput): ReviewIdentity {
  const mapping = instance.model_class_mapping;
  const supported = Boolean(mapping) && mapping !== "NOT_ESTABLISHED";
  const doctorLabel = instance.doctor_authored_identity?.label?.trim() || null;
  const doctorFdi =
    typeof instance.doctor_authored_identity?.fdi === "number"
      ? instance.doctor_authored_identity.fdi
      : null;
  const missing = instance.missing_explicit === true;
  let display: string;
  if (missing) display = "Doctor-authored missing";
  else if (doctorLabel) display = `Doctor-authored ${doctorLabel}`;
  else if (doctorFdi != null) display = `Doctor-authored FDI ${doctorFdi}`;
  else if (supported && instance.semantic_label) display = instance.semantic_label;
  else display = "Unassigned · requires review";
  const doctorAuthoredTruth: DoctorIdentityTruth = missing || doctorLabel || doctorFdi != null
    ? "DOCTOR_AUTHORED"
    : "NOT_AVAILABLE";
  const visualLabel =
    doctorLabel ?? (doctorFdi != null ? `FDI ${doctorFdi}` : null);
  return {
    instanceId: instance.instance_id,
    supported,
    display,
    rawModelClass: instance.raw_model_class ?? null,
    rawModelClassIsFdi: false,
    fdi: null,
    missingStatus: missing ? "EXPLICIT" : "NOT_AVAILABLE",
    doctorAuthoredLabel: doctorLabel ?? (doctorFdi != null ? String(doctorFdi) : null),
    doctorAuthoredTruth,
    verificationState: resolveVerificationState(instance),
    visualLabel,
  };
}

export function assertPresentationExcluded(
  consumer: string,
  record: { truthClass?: string | null; truth_class?: string | null; presentationOnly?: boolean },
): void {
  const truth = record.truthClass ?? record.truth_class;
  const presentation = truth === "PRESENTATION_ONLY" || record.presentationOnly === true;
  if (
    presentation &&
    (PRESENTATION_EXCLUDED_FROM as readonly string[]).includes(consumer)
  ) {
    throw new Error(`Presentation-only geometry cannot enter ${consumer}.`);
  }
}

export interface ReviewLayerModel {
  source: { role: "SOURCE"; truthClass: "OBSERVED" };
  modelPrediction: { role: "MODEL_PREDICTION"; truthClass: "PREDICTED"; immutable: true };
  doctorModified: {
    role: "DOCTOR_MODIFIED";
    truthClass: "PREDICTED" | "PROPOSED";
    clinicalVerification: false;
  };
  presentation: {
    role: "PRESENTATION_ONLY";
    truthClass: "PRESENTATION_ONLY";
    excludedFrom: readonly PipelineConsumer[];
  };
}

export function reviewLayerModel(
  instances: readonly { review_state?: string; truth_state?: string }[],
): ReviewLayerModel {
  const modified = instances.some(
    (instance) =>
      instance.review_state === "DOCTOR_MODIFIED" ||
      instance.review_state === "DOCTOR_REJECTED" ||
      instance.truth_state === "PROPOSED" ||
      instance.truth_state === "INVALID",
  );
  return {
    source: { role: "SOURCE", truthClass: "OBSERVED" },
    modelPrediction: { role: "MODEL_PREDICTION", truthClass: "PREDICTED", immutable: true },
    doctorModified: {
      role: "DOCTOR_MODIFIED",
      truthClass: modified ? "PROPOSED" : "PREDICTED",
      clinicalVerification: false,
    },
    presentation: {
      role: "PRESENTATION_ONLY",
      truthClass: "PRESENTATION_ONLY",
      excludedFrom: PRESENTATION_EXCLUDED_FROM,
    },
  };
}
