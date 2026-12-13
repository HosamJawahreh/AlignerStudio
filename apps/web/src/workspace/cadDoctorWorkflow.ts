/**
 * Doctor-facing CAD workflow presentation.
 * Maps backend WorkflowStepId → CASE…PRODUCTION without changing domain truth.
 */

import type { WorkflowStepId } from "../workflow";
import type { ReconstructionPhase } from "./reconstructionPresentation";

/** Primary doctor workflow surface — not a backend enum. */
export type CadDoctorStepId =
  | "case"
  | "scan"
  | "segment"
  | "review"
  | "rebuild"
  | "refine"
  | "setup"
  | "staging"
  | "production";

export interface CadDoctorStep {
  id: CadDoctorStepId;
  label: string;
  /** Backend step this presentation step navigates to when clicked. */
  backendStep: WorkflowStepId;
  current: boolean;
  available: boolean;
}

export const CAD_DOCTOR_STEP_ORDER: readonly CadDoctorStepId[] = [
  "case",
  "scan",
  "segment",
  "review",
  "rebuild",
  "refine",
  "setup",
  "staging",
  "production",
] as const;

export const CAD_DOCTOR_STEP_LABELS: Record<CadDoctorStepId, string> = {
  case: "Case",
  scan: "Scan",
  segment: "Segment",
  review: "Review",
  rebuild: "Rebuild",
  refine: "Refine",
  setup: "Setup",
  staging: "Staging",
  production: "Production",
};

export interface CadDoctorWorkflowInput {
  workspace: WorkflowStepId;
  hasCase: boolean;
  scansReady: boolean;
  segmentationReady: boolean;
  reconstructionPhase?: ReconstructionPhase | null;
  treatmentAvailable: boolean;
  stagingAvailable: boolean;
  productionReachable: boolean;
  /** Case-intake sub-phase when importing scans. */
  scanPhaseActive?: boolean;
}

function resolveCurrentStep(input: CadDoctorWorkflowInput): CadDoctorStepId {
  const { workspace, reconstructionPhase, scanPhaseActive } = input;
  if (workspace === "case-intake") {
    return scanPhaseActive || input.scansReady ? "scan" : "case";
  }
  if (workspace === "analysis") {
    if (
      reconstructionPhase === "REBUILDING" ||
      reconstructionPhase === "BASE_BUILDING"
    ) {
      return "rebuild";
    }
    if (
      reconstructionPhase === "REBUILT" ||
      reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
      reconstructionPhase === "VERIFY"
    ) {
      return "rebuild";
    }
    if (input.segmentationReady) return "review";
    return "segment";
  }
  if (workspace === "treatment-setup") return "setup";
  if (workspace === "staging") return "staging";
  if (workspace === "refinement") return "refine";
  if (workspace === "validation" || workspace === "production") return "production";
  return "case";
}

function stepAvailable(id: CadDoctorStepId, input: CadDoctorWorkflowInput): boolean {
  switch (id) {
    case "case":
      return true;
    case "scan":
      return input.hasCase;
    case "segment":
    case "review":
      return input.scansReady || input.segmentationReady;
    case "rebuild":
      return input.segmentationReady;
    case "refine":
      return input.treatmentAvailable;
    case "setup":
      return input.segmentationReady;
    case "staging":
      return input.stagingAvailable || input.treatmentAvailable;
    case "production":
      return input.productionReachable || input.treatmentAvailable;
    default:
      return false;
  }
}

export function resolveCadDoctorWorkflow(input: CadDoctorWorkflowInput): {
  steps: CadDoctorStep[];
  current: CadDoctorStepId;
} {
  const current = resolveCurrentStep(input);
  const steps = CAD_DOCTOR_STEP_ORDER.map((id) => ({
    id,
    label: CAD_DOCTOR_STEP_LABELS[id],
    backendStep: backendStepForCadDoctorStep(id, input),
    current: id === current,
    available: stepAvailable(id, input),
  }));
  return { steps, current };
}

export function backendStepForCadDoctorStep(
  id: CadDoctorStepId,
  input: CadDoctorWorkflowInput,
): WorkflowStepId {
  switch (id) {
    case "case":
    case "scan":
      return "case-intake";
    case "segment":
    case "review":
    case "rebuild":
      return "analysis";
    case "refine":
      return input.treatmentAvailable ? "refinement" : "analysis";
    case "setup":
      return "treatment-setup";
    case "staging":
      return "staging";
    case "production":
      return "production";
    default:
      return "case-intake";
  }
}

export function cadDoctorNextLabel(current: CadDoctorStepId): string {
  switch (current) {
    case "case":
      return "Edit Scans";
    case "scan":
      return "Segment";
    case "segment":
      return "Review teeth";
    case "review":
      return "Continue";
    case "rebuild":
      return "Verify";
    case "refine":
      return "Open setup";
    case "setup":
      return "Open staging";
    case "staging":
      return "Production review";
    case "production":
      return "Done";
    default:
      return "Continue";
  }
}
