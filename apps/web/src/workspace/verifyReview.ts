/**
 * Verify Teeth review model.
 *
 * The server keeps the model proposal (derived identity) and the doctor's decisions side by side,
 * bound to the rebuilt scan, segmentation and identity they were made against. This module turns
 * that review into doctor-facing numbering, labels, inspector copy and the Accept gate. It never
 * promotes a proposal to verified and never shows a review bound to other geometry.
 */

import type { ReconArch } from "./autoReconstruction";
import type { VerifyHandoff } from "./verifyHandoff";

export type VerifyToothStatus =
  | "verified"
  | "requires_review"
  | "not_available"
  | "doctor_override"
  | "doctor_confirmed"
  | "missing"
  | "excluded_fragment";

export type VerifyDecisionKind = "doctor_override" | "doctor_confirmed" | "missing";
/** `undo` restores the doctor's previous state for the tooth; `clear` returns to the model proposal. */
export type VerifyDecisionAction = VerifyDecisionKind | "clear" | "undo";

export interface VerifyToothDecision {
  tooth_instance_id: string;
  arch: ReconArch;
  decision: VerifyDecisionKind;
  fdi: number | null;
  decided_at: string;
  author: string;
}

export interface VerifyReviewTooth {
  tooth_instance_id: string;
  arch: ReconArch;
  sequence_index: number | null;
  model_proposed: {
    fdi_candidate: number | null;
    identity_state: string;
    reasons: string[];
  };
  status: VerifyToothStatus;
  /** Number shown as the tooth's identity: verified or doctor-set only. */
  fdi: number | null;
  /** Model proposal valid for the arch (shown as a proposal, never as verified). */
  proposed_fdi: number | null;
  decision: VerifyToothDecision | null;
}

export interface VerifyReviewBinding {
  source_scan_sha256: string | null;
  segmentation_artifact_sha256: string | null;
  identity_artifact_sha256: string | null;
  rebuilt_mesh_sha256: string | null;
}

export interface VerifyReviewBlocker {
  code: string;
  arch?: ReconArch;
  tooth_instance_id?: string;
  tooth_instance_ids?: string[];
  fdi?: number | number[] | null;
}

export interface VerifyReviewAcceptance {
  accepted_at: string;
  author: string;
  review_sha256: string;
  statement: string;
  clinical_validation: "NOT_ESTABLISHED";
}

export interface VerifyReviewCheck {
  id: string;
  passed: boolean;
  review_required?: Array<Record<string, unknown>>;
  reports?: Partial<Record<ReconArch, {
    algorithm?: string;
    algorithm_version?: string;
    status?: string;
    source_upload_sha256?: string;
    segmentation_artifact_sha256?: string;
  }>>;
  clinical_validation?: "NOT_ESTABLISHED";
}

export interface VerifyReview {
  schema: "verify_review/v1";
  case_id: string;
  state: "unavailable" | "open" | "accepted";
  problems: { arch: ReconArch; code: string }[];
  previous_review_invalidated: boolean;
  bindings: Partial<Record<ReconArch, VerifyReviewBinding>>;
  teeth: VerifyReviewTooth[];
  absent_fdi?: Partial<Record<ReconArch, number[]>>;
  excluded_tooth_refs?: Partial<Record<ReconArch, string>>;
  summary: Partial<Record<ReconArch, Record<string, number>>>;
  gate: { passed: boolean; blockers: VerifyReviewBlocker[] };
  /** Read-only automated checks; findings are not doctor decisions. */
  checks?: VerifyReviewCheck[];
  review_sha256: string;
  acceptance: VerifyReviewAcceptance | null;
  clinical_validation: "NOT_ESTABLISHED";
}

export interface VerifyAcceptedState {
  schema: "verify_review/v1";
  case_id: string;
  review_sha256: string;
  acceptance: VerifyReviewAcceptance;
  teeth: VerifyReviewTooth[];
  bindings: Partial<Record<ReconArch, VerifyReviewBinding>>;
  clinical_validation: "NOT_ESTABLISHED";
}

export interface AutomaticReviewDraft {
  case_id: string;
  review_sha256: string;
  bindings: Partial<Record<ReconArch, VerifyReviewBinding>>;
  acceptance: null;
  planning_ready: true;
  absent_fdi?: Partial<Record<ReconArch, number[]>>;
  excluded_tooth_refs?: Partial<Record<ReconArch, string>>;
  review_required?: {
    code: string;
    arch?: ReconArch;
    tooth_ref?: string;
    segmented_instances?: number;
    available_positions?: number;
  }[];
}

const ARCHES: readonly ReconArch[] = ["upper", "lower"];
const QUADRANTS: Record<ReconArch, readonly [number, number]> = { upper: [1, 2], lower: [4, 3] };

/** The review describes exactly the rebuilt scans, segmentation and identity on screen. */
export function reviewMatchesHandoff(review: VerifyReview | null, handoff: VerifyHandoff | null): boolean {
  if (!review || !handoff) return false;
  return ARCHES.every((arch) => {
    const bound = review.bindings[arch];
    const shown = handoff.arches[arch];
    return (
      Boolean(bound && shown) &&
      bound!.rebuilt_mesh_sha256 === shown.rebuiltMeshSha256 &&
      bound!.identity_artifact_sha256 === shown.identityArtifactSha256 &&
      bound!.segmentation_artifact_sha256 === shown.segmentationArtifactSha256 &&
      bound!.source_scan_sha256 === shown.sourceScanSha256
    );
  });
}

export function isFdiForArch(fdi: number, arch: ReconArch): boolean {
  const quadrant = Math.floor(fdi / 10);
  const position = fdi % 10;
  return Number.isInteger(fdi) && QUADRANTS[arch].includes(quadrant) && position >= 1 && position <= 8;
}

/** FDI positions of an arch in chart order (patient right on the viewer's left). */
export function archFdiPositions(arch: ReconArch): number[] {
  const [right, left] = QUADRANTS[arch];
  return [
    ...[8, 7, 6, 5, 4, 3, 2, 1].map((p) => right * 10 + p),
    ...[1, 2, 3, 4, 5, 6, 7, 8].map((p) => left * 10 + p),
  ];
}

/**
 * Candidate absent slots bracketed by consecutively reviewed teeth in the same FDI quadrant.
 * This is a review prompt only: it never writes `absent_fdi` or shifts neighboring identities.
 */
export function suggestedMissingPositions(
  review: VerifyReview,
  arch: ReconArch,
): number[] {
  const ordered = review.teeth
    .filter((tooth) =>
      tooth.arch === arch &&
      tooth.status !== "excluded_fragment" &&
      ["verified", "doctor_confirmed", "doctor_override"].includes(tooth.status),
    )
    .sort((a, b) => (a.sequence_index ?? Number.MAX_SAFE_INTEGER) - (b.sequence_index ?? Number.MAX_SAFE_INTEGER));
  const suggestions = new Set<number>();
  for (let i = 1; i < ordered.length; i += 1) {
    const previous = ordered[i - 1]!;
    const current = ordered[i]!;
    const previousFdi = previous.fdi;
    const currentFdi = current.fdi;
    if (previousFdi === null || currentFdi === null) continue;
    if (Math.floor(previousFdi / 10) !== Math.floor(currentFdi / 10)) continue;
    const lower = Math.min(previousFdi % 10, currentFdi % 10);
    const upper = Math.max(previousFdi % 10, currentFdi % 10);
    for (let position = lower + 1; position < upper; position += 1) {
      suggestions.add(Math.floor(previousFdi / 10) * 10 + position);
    }
  }
  return [...suggestions].sort((a, b) => a - b);
}

const POSITION_NAMES = [
  "",
  "central incisor",
  "lateral incisor",
  "canine",
  "first premolar",
  "second premolar",
  "first molar",
  "second molar",
  "third molar",
];
const QUADRANT_NAMES = ["", "Upper right", "Upper left", "Lower left", "Lower right"];

export function toothName(fdi: number | null): string | null {
  if (fdi === null) return null;
  const quadrant = Math.floor(fdi / 10);
  const position = fdi % 10;
  if (!QUADRANT_NAMES[quadrant] || !POSITION_NAMES[position]) return null;
  return `${QUADRANT_NAMES[quadrant]} ${POSITION_NAMES[position]}`;
}

export type VerifyLabelState = "verified" | "doctor" | "review" | "unavailable" | "missing";

export interface VerifyToothLabel {
  text: string;
  state: VerifyLabelState;
}

/**
 * On-tooth label. Verified and doctor numbers plain; a proposal under review is marked with "?";
 * a tooth without an established number gets no number at all; missing is muted.
 */
export function verifyToothLabel(tooth: VerifyReviewTooth): VerifyToothLabel {
  switch (tooth.status) {
    case "verified":
      return tooth.fdi !== null ? { text: String(tooth.fdi), state: "verified" } : { text: "?", state: "review" };
    case "doctor_override":
    case "doctor_confirmed":
      return tooth.fdi !== null ? { text: String(tooth.fdi), state: "doctor" } : { text: "?", state: "review" };
    case "missing":
      return { text: "\u00d7", state: "missing" };
    case "excluded_fragment":
      return { text: "\u00d7", state: "missing" };
    case "requires_review":
      return { text: tooth.proposed_fdi !== null ? `${tooth.proposed_fdi}?` : "?", state: "review" };
    default:
      return { text: "?", state: "unavailable" };
  }
}

export const VERIFY_STATUS_LABEL: Record<VerifyToothStatus, string> = {
  verified: "Verified",
  requires_review: "Requires review",
  not_available: "Not available",
  doctor_override: "Changed by doctor",
  doctor_confirmed: "Confirmed by doctor",
  missing: "Missing",
  excluded_fragment: "Excluded scan fragment",
};

const REVIEW_STATE_LABEL: Record<VerifyToothStatus, string> = {
  verified: "No action needed",
  requires_review: "Needs your decision",
  not_available: "Needs your decision",
  doctor_override: "Doctor decision",
  doctor_confirmed: "Doctor decision",
  missing: "Marked missing by doctor",
  excluded_fragment: "Excluded scan fragment by doctor review",
};

const REASON_COPY: Record<string, string> = {
  no_consistent_fdi_position: "Its position along the arch is not consistent.",
  no_model_tooth_type: "The tooth type could not be determined.",
  model_tooth_type_disagrees: "The tooth shape does not match the proposed position.",
  patient_side_conflict: "The patient side is uncertain.",
  ambiguous_alternative_position: "Another position fits almost as well.",
  adjacent_inferred_missing_tooth_unconfirmed: "A neighbouring tooth may be missing.",
};
const FRAME_REASON = "The arch orientation could not be confirmed.";

/** At most two short doctor sentences for why a tooth needs review. */
export function reviewReasons(tooth: VerifyReviewTooth): string[] {
  if (tooth.status !== "requires_review" && tooth.status !== "not_available") return [];
  const copy = tooth.model_proposed.reasons.map((code) => REASON_COPY[code] ?? FRAME_REASON);
  const unique = [...new Set(copy)];
  if (unique.length === 0) unique.push("The tooth number could not be established.");
  return unique.slice(0, 2);
}

export interface VerifyInspectorModel {
  toothInstanceId: string;
  title: string;
  numberLabel: string;
  arch: string;
  status: VerifyToothStatus;
  identityStatus: string;
  reviewState: string;
  reasons: string[];
  canConfirm: boolean;
  canUndo: boolean;
  isMissing: boolean;
}

export function verifyInspector(tooth: VerifyReviewTooth | null): VerifyInspectorModel | null {
  if (!tooth) return null;
  const shown = tooth.fdi ?? null;
  // Only a tooth under review shows the model's proposal; a tooth without one never gets a number.
  const proposal = tooth.status === "requires_review" ? tooth.proposed_fdi : null;
  const numberLabel =
    shown !== null
      ? String(shown)
      : tooth.status === "missing"
        ? "Missing"
        : proposal !== null
          ? `${proposal} (proposed)`
          : "Not established";
  return {
    toothInstanceId: tooth.tooth_instance_id,
    title:
      toothName(shown ?? (tooth.status === "missing" ? tooth.proposed_fdi : proposal)) ?? "Unidentified tooth",
    numberLabel,
    arch: tooth.arch === "upper" ? "Upper" : "Lower",
    status: tooth.status,
    identityStatus: VERIFY_STATUS_LABEL[tooth.status],
    reviewState: REVIEW_STATE_LABEL[tooth.status],
    reasons: reviewReasons(tooth),
    canConfirm:
      tooth.decision === null && tooth.status === "requires_review" && tooth.proposed_fdi !== null,
    canUndo: tooth.decision !== null,
    isMissing: tooth.status === "missing",
  };
}

export interface VerifyNumberOption {
  fdi: number;
  /** Another tooth already shows this number. */
  taken: boolean;
  current: boolean;
}

export function numberOptions(review: VerifyReview, tooth: VerifyReviewTooth): VerifyNumberOption[] {
  const taken = new Set(
    review.teeth
      .filter((t) => t.tooth_instance_id !== tooth.tooth_instance_id && t.fdi !== null)
      .map((t) => t.fdi as number),
  );
  return archFdiPositions(tooth.arch).map((fdi) => ({
    fdi,
    taken: taken.has(fdi),
    current: tooth.fdi === fdi,
  }));
}

export interface ArchNumbering {
  arch: ReconArch;
  label: string;
  numbered: number;
  total: number;
  teeth: VerifyReviewTooth[];
}

/** Per-arch rows in arch order, with "numbered / total" (missing teeth excluded from total). */
export function archNumbering(review: VerifyReview): ArchNumbering[] {
  return ARCHES.filter((arch) => review.teeth.some((t) => t.arch === arch)).map((arch) => {
    const teeth = review.teeth.filter((t) => t.arch === arch && t.status !== "excluded_fragment");
    const present = teeth.filter((t) => t.status !== "missing");
    return {
      arch,
      label: arch === "upper" ? "Upper" : "Lower",
      numbered: present.filter((t) => t.fdi !== null).length,
      total: present.length,
      teeth,
    };
  });
}

/** One concise doctor sentence for why Accept is unavailable, or null when it is. */
export function acceptBlockerText(review: VerifyReview | null): string | null {
  if (!review) return "Loading tooth numbering\u2026";
  if (review.state === "unavailable") return "The rebuilt model changed. Return to Rebuild Scans.";
  const blockers = review.gate.blockers;
  if (blockers.length === 0) return null;
  const unresolved = blockers.filter((b) => b.code === "unresolved_review").length;
  if (unresolved > 0) {
    return unresolved === 1 ? "1 tooth requires review." : `${unresolved} teeth require review.`;
  }
  const first = blockers[0];
  const fdi = Array.isArray(first.fdi) ? first.fdi : first.fdi != null ? [first.fdi] : [];
  switch (first.code) {
    case "duplicate_fdi":
      return `Tooth number ${fdi[0]} is used twice.`;
    case "invalid_fdi":
      return `Tooth number ${fdi[0]} is not valid for this arch.`;
    case "ordering_conflict":
      return `Tooth numbers ${fdi[0]} and ${fdi[1]} are out of order along the arch.`;
    case "no_teeth":
      return "No teeth were found on one arch.";
    case "orphan_decision":
      return "A saved decision no longer matches this scan.";
    default:
      return "The rebuilt model changed. Return to Rebuild Scans.";
  }
}

/** Next → Screen 3 opens only on the doctor's acceptance of the current review. */
export function canContinueToScreen3(review: VerifyReview | null): boolean {
  return review !== null && review.state === "accepted" && review.acceptance !== null && review.gate.passed;
}

/** Doctor message for a rejected decision. */
export function decisionErrorText(code: string | null): string {
  switch (code) {
    case "duplicate_fdi":
      return "That number is already used by another tooth.";
    case "invalid_fdi":
      return "That number is not valid for this arch.";
    case "nothing_to_confirm":
      return "There is no proposed number to confirm.";
    case "nothing_to_undo":
      return "There is no change to undo for this tooth.";
    case "case_not_current":
      return "The rebuilt model changed. Return to Rebuild Scans.";
    case "review_changed":
      return "The numbering changed. Review it again before accepting.";
    case "gate_blocked":
      return "Resolve the open review items before accepting.";
    case "invalid_confirmation_targets":
      return "The current 46–48 proposals changed. Refresh the numbering and confirm again.";
    default:
      return "The change could not be saved. Try again.";
  }
}

/**
 * Labels for the viewer, keyed by tooth_instance_id (= tooth_ref). `review` must already be the
 * review bound to the geometry on screen (see `useVerifyReview`); empty when not shown.
 */
export function verifyLabels(
  review: VerifyReview | null,
  shown: boolean,
): Map<string, VerifyToothLabel> {
  const labels = new Map<string, VerifyToothLabel>();
  if (!review || !shown || review.state === "unavailable") return labels;
  for (const tooth of review.teeth) labels.set(tooth.tooth_instance_id, verifyToothLabel(tooth));
  return labels;
}
