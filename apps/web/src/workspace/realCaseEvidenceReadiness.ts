/**
 * Screen 2 real-case evidence readiness — deterministic checklist.
 * Verify evidence may be claimed only when every item passes; otherwise the
 * evidence is BLOCKED. Pure function: shared by unit tests and the capture harness.
 */

import type { PipelineDiagnostic } from "../api/client";
import type { DoctorViewId } from "./DoctorViewPad";
import type { DoctorViewPoseCheck } from "./doctorViewCamera";

type Arch = "upper" | "lower";
const ARCHES: readonly Arch[] = ["upper", "lower"];
const DOCTOR_VIEWS: readonly DoctorViewId[] = ["front", "three_quarter", "upper", "lower"];
const SHA256 = /^[0-9a-f]{64}$/;

export interface UploadedScanBinding {
  /** SHA-256 of the STL file the operator uploaded. */
  uploadedSha256: string | null;
  /** SHA-256 the case record reports for that arch's intake artifact. */
  caseSha256: string | null;
}

export type SegmentationArchEvidence = Pick<
  PipelineDiagnostic,
  "state" | "source_kind" | "tooth_instance_count" | "fixture" | "provenance" | "segmentation_truth_state"
> & { tooth_instances?: readonly unknown[] };

export interface RealCaseEvidenceInput {
  scans: Record<Arch, UploadedScanBinding>;
  segmentation: Record<Arch, SegmentationArchEvidence | null>;
  /** Any fixture, demo, or synthetic substitute observed anywhere in the run. */
  fixtureUsed: boolean;
  reconstructionCompleted: boolean;
  verifyReachable: boolean;
  /** Pose checks for the Verify captures, one per Doctor view. */
  verifyCaptures: readonly DoctorViewPoseCheck[];
}

export type EvidenceChecklistId =
  | "real_scans_bound"
  | "real_segmentation_instances"
  | "no_fixture"
  | "reconstruction_completed"
  | "verify_reachable"
  | "camera_preset_canonical"
  | "upper_lower_orientation";

export interface EvidenceChecklistItem {
  id: EvidenceChecklistId;
  pass: boolean;
  detail: string;
}

export interface RealCaseEvidenceReadiness {
  status: "VERIFY_EVIDENCE_READY" | "BLOCKED";
  verifyEvidenceAllowed: boolean;
  checklist: EvidenceChecklistItem[];
  blockers: string[];
}

function instanceCount(arch: SegmentationArchEvidence): number {
  return Math.max(arch.tooth_instances?.length ?? 0, arch.tooth_instance_count ?? 0);
}

function segmentationFailedOrUnavailable(arch: SegmentationArchEvidence): boolean {
  return (
    arch.state === "segmentation_failed" ||
    arch.state === "blocked_by_environment" ||
    arch.state === "model_unavailable" ||
    arch.segmentation_truth_state === "failed" ||
    arch.segmentation_truth_state === "blocked_by_environment" ||
    arch.segmentation_truth_state === "not_available"
  );
}

function scansItem(input: RealCaseEvidenceInput): EvidenceChecklistItem {
  const problems: string[] = [];
  for (const arch of ARCHES) {
    const scan = input.scans[arch];
    if (!scan.uploadedSha256 || !SHA256.test(scan.uploadedSha256)) {
      problems.push(`${arch}: uploaded scan hash missing`);
    } else if (scan.caseSha256 !== scan.uploadedSha256) {
      problems.push(`${arch}: case is not bound to the uploaded scan`);
    }
  }
  return {
    id: "real_scans_bound",
    pass: problems.length === 0,
    detail: problems.length ? problems.join("; ") : "Both uploaded scans are bound to the case by SHA-256.",
  };
}

function segmentationItem(input: RealCaseEvidenceInput): EvidenceChecklistItem {
  const problems: string[] = [];
  for (const arch of ARCHES) {
    const seg = input.segmentation[arch];
    if (!seg) problems.push(`${arch}: segmentation not run`);
    else if (segmentationFailedOrUnavailable(seg)) problems.push(`${arch}: segmentation ${seg.state}`);
    else if (instanceCount(seg) === 0) problems.push(`${arch}: no tooth instances`);
  }
  return {
    id: "real_segmentation_instances",
    pass: problems.length === 0,
    detail: problems.length ? problems.join("; ") : "Real segmentation produced tooth instances on both arches.",
  };
}

function fixtureItem(input: RealCaseEvidenceInput): EvidenceChecklistItem {
  const problems: string[] = [];
  if (input.fixtureUsed) problems.push("a fixture or demo substitute was used");
  for (const arch of ARCHES) {
    const seg = input.segmentation[arch];
    if (!seg) continue;
    if (seg.fixture === true || seg.provenance === "fixture") problems.push(`${arch}: fixture segmentation`);
    if (seg.source_kind !== "uploaded_real_case") problems.push(`${arch}: source is ${seg.source_kind}, not an uploaded case`);
  }
  return {
    id: "no_fixture",
    pass: problems.length === 0,
    detail: problems.length ? problems.join("; ") : "No fixture, demo, or synthetic substitute was used.",
  };
}

function cameraItems(input: RealCaseEvidenceInput): [EvidenceChecklistItem, EvidenceChecklistItem] {
  const byView = new Map(input.verifyCaptures.map((check) => [check.view, check]));
  const missing = DOCTOR_VIEWS.filter((view) => !byView.has(view));
  const nonCanonical = DOCTOR_VIEWS.filter((view) => byView.has(view) && !byView.get(view)!.canonicalPreset);
  const presetProblems = [
    ...missing.map((view) => `${view}: not captured`),
    ...nonCanonical.map((view) => `${view}: ${byView.get(view)!.reasons.join(", ") || "not canonical"}`),
  ];
  const orientationProblems = (["upper", "lower"] as const)
    .filter((view) => !byView.get(view)?.orientationCorrect)
    .map((view) => `${view}: orientation not verified`);
  return [
    {
      id: "camera_preset_canonical",
      pass: presetProblems.length === 0,
      detail: presetProblems.length
        ? presetProblems.join("; ")
        : "Front, 3-quarter, Upper, and Lower captures use the canonical Doctor presets.",
    },
    {
      id: "upper_lower_orientation",
      pass: orientationProblems.length === 0,
      detail: orientationProblems.length
        ? orientationProblems.join("; ")
        : "Upper is viewed from below and Lower from above, both from the anterior side.",
    },
  ];
}

export function assessRealCaseEvidence(input: RealCaseEvidenceInput): RealCaseEvidenceReadiness {
  const [cameraCanonical, orientation] = cameraItems(input);
  const checklist: EvidenceChecklistItem[] = [
    scansItem(input),
    segmentationItem(input),
    fixtureItem(input),
    {
      id: "reconstruction_completed",
      pass: input.reconstructionCompleted,
      detail: input.reconstructionCompleted ? "Reconstruction completed." : "Reconstruction did not complete.",
    },
    {
      id: "verify_reachable",
      pass: input.verifyReachable,
      detail: input.verifyReachable ? "Verify Teeth was reached." : "Verify Teeth was not reached.",
    },
    cameraCanonical,
    orientation,
  ];
  const blockers = checklist.filter((item) => !item.pass).map((item) => `${item.id}: ${item.detail}`);
  const ready = blockers.length === 0;
  return {
    status: ready ? "VERIFY_EVIDENCE_READY" : "BLOCKED",
    verifyEvidenceAllowed: ready,
    checklist,
    blockers,
  };
}
