/**
 * Doctor-facing wording for Screen 3. Server codes, refs and hashes stay in data
 * attributes and tests; the visible UI uses FDI numbers and clinical language only.
 */

import type { DofField } from "./movement";
import {
  archIdentityDerived,
  displayableFdi,
  isFdiForArch,
  type CaseToothIdentity,
} from "../workspace/toothIdentity";
import type { Arch, ConventionConfig, ToothRef, ToothView } from "./types";

const TOOTH_NAMES: Record<number, string> = {
  1: "central incisor",
  2: "lateral incisor",
  3: "canine",
  4: "first premolar",
  5: "second premolar",
  6: "first molar",
  7: "second molar",
  8: "third molar",
};

const QUADRANT_NAMES: Record<number, string> = {
  1: "Upper right",
  2: "Upper left",
  3: "Lower left",
  4: "Lower right",
};

/** "Upper 5" for a tooth without an accepted FDI number (regression fixtures only). */
function fallbackLabel(toothRef: ToothRef): string {
  const [arch, , index] = toothRef.split(":");
  const archLabel = arch === "upper" ? "Upper" : arch === "lower" ? "Lower" : "Tooth";
  return index ? `${archLabel} ${index}` : archLabel;
}

export function toothNumber(
  tooth: Pick<ToothView, "tooth_ref" | "accepted_fdi" | "demo_label"> | null | undefined,
  toothRef?: ToothRef,
): string {
  if (tooth?.demo_label) return tooth.demo_label;
  if (tooth?.accepted_fdi != null) return String(tooth.accepted_fdi);
  return fallbackLabel(tooth?.tooth_ref ?? toothRef ?? "");
}

/** Compact, explicit FDI text for on-tooth badges; non-FDI fallbacks are not shown. */
export function fdiBadgeText(label: string | undefined): string | null {
  const match = /^([1-4][1-8])(?: \(review\))?$/.exec(label ?? "");
  if (!match) return null;
  return match[1];
}

export function toothName(fdi: number | null | undefined): string | null {
  if (fdi == null) return null;
  const quadrant = QUADRANT_NAMES[Math.floor(fdi / 10)];
  const name = TOOTH_NAMES[fdi % 10];
  return quadrant && name ? `${quadrant} ${name}` : null;
}

/** Dental chart order within an arch: the patient's right on the viewer's left. */
export function chartOrder(
  tooth: Pick<ToothView, "accepted_fdi" | "demo_chart_index"> | null | undefined,
): number {
  if (tooth?.demo_chart_index != null) return tooth.demo_chart_index;
  const fdi = tooth?.accepted_fdi;
  if (fdi == null) return 1000;
  const quadrant = Math.floor(fdi / 10);
  const position = fdi % 10;
  return quadrant === 1 || quadrant === 4 ? 10 - position : 10 + position;
}

function canonicalIdentityToothRef(toothRef: string, arch: Arch): string | null {
  const match = /^(?:tgnet:)?(upper|lower):instance:([1-9]\d*)$/.exec(toothRef);
  if (!match || match[1] !== arch) return null;
  return `${arch}:instance:${match[2]}`;
}

/** Labels for a map lookup of every tooth in the plan, by `tooth_ref`. */
export function toothLabels(
  teeth:
    | readonly Pick<ToothView, "tooth_ref" | "arch" | "accepted_fdi" | "demo_label">[]
    | null
    | undefined,
  identity: CaseToothIdentity | null = null,
  sourceScanSha256ByArch: Partial<Record<Arch, string>> = {},
): Map<ToothRef, string> {
  return new Map(
    (teeth ?? []).map((tooth) => {
      const payload = identity?.byArch[tooth.arch];
      const sourceSha256 = sourceScanSha256ByArch[tooth.arch];
      const record =
        sourceSha256 !== undefined &&
        payload &&
        archIdentityDerived(payload, tooth.arch) &&
        payload.source_mesh_sha256 === sourceSha256
          ? payload.records?.find(
            (item) =>
            canonicalIdentityToothRef(item.tooth_instance_id, tooth.arch) ===
              tooth.tooth_ref &&
            item.arch === tooth.arch,
          )
          : undefined;
      const verifiedFdi = record ? displayableFdi(record, tooth.arch) : null;
      const reviewFdi =
        record?.identity_state === "requires_review" &&
        isFdiForArch(record.fdi_candidate, tooth.arch)
          ? record.fdi_candidate
          : null;
      const label =
        tooth.accepted_fdi != null
          ? toothNumber(tooth)
          : verifiedFdi != null
            ? String(verifiedFdi)
            : reviewFdi != null
              ? `${reviewFdi} (review)`
              : toothNumber(tooth);
      return [tooth.tooth_ref, label];
    }),
  );
}

export interface DofPresentation {
  label: string;
  unit: "mm" | "°";
  minus: string;
  plus: string;
  /** Which convention status governs the sign/meaning of this DOF (pending review). */
  review: "rotation_sign_status" | "l0_delta_semantics_status" | null;
}

/** Rows in the order a clinician reads them; signs follow the server convention. */
export const DOF_ORDER: readonly DofField[] = [
  "facial_mm",
  "mesial_mm",
  "extrusion_mm",
  "tip_deg",
  "torque_deg",
  "rotation_deg",
];

export const DOF_PRESENTATION: Record<DofField, DofPresentation> = {
  facial_mm: {
    label: "Lingual / Buccal",
    unit: "mm",
    minus: "Lingual",
    plus: "Buccal",
    review: null,
  },
  mesial_mm: {
    label: "Mesial / Distal",
    unit: "mm",
    minus: "Distal",
    plus: "Mesial",
    review: null,
  },
  extrusion_mm: {
    label: "Intrusion / Extrusion",
    unit: "mm",
    minus: "Intrusion",
    plus: "Extrusion",
    review: null,
  },
  tip_deg: { label: "Tip", unit: "°", minus: "−", plus: "+", review: "l0_delta_semantics_status" },
  torque_deg: {
    label: "Torque",
    unit: "°",
    minus: "−",
    plus: "+",
    review: "l0_delta_semantics_status",
  },
  rotation_deg: {
    label: "Rotation",
    unit: "°",
    minus: "−",
    plus: "+",
    review: "rotation_sign_status",
  },
};

/** True when the sign or meaning of this DOF still awaits a clinical decision. */
export function dofReviewPending(field: DofField, config: ConventionConfig | null): boolean {
  const key = DOF_PRESENTATION[field].review;
  if (!key || !config) return false;
  return config[key] === "requires_review";
}

export function formatDof(field: DofField, value: number): string {
  const digits = DOF_PRESENTATION[field].unit === "mm" ? 2 : 1;
  const text = value.toFixed(digits);
  return Number(text) === 0 ? (0).toFixed(digits) : text;
}

const MESSAGES: Record<string, string> = {
  tooth_locked: "This tooth is locked.",
  tooth_excluded: "This tooth is not part of the plan (marked missing in Verify Teeth).",
  tooth_frame_requires_review:
    "This tooth's orientation needs clinical review, so it stays locked for now.",
  tooth_frame_missing: "This tooth cannot be moved: no orientation is available.",
  mutations_not_allowed: "The plan is read-only.",
  version_conflict: "The plan was changed elsewhere. The latest plan is shown; apply again.",
  dofs_invalid: "Enter a number.",
  dofs_unavailable: "Typed values are unavailable for a selected tooth; use the +/− steps.",
  edit_no_change: "Nothing changed.",
  fdi_number_invalid: "Enter a valid permanent-tooth FDI identity.",
  fdi_identity_not_accepted: "This FDI identity has not been accepted in Verify Teeth.",
  tooth_status_invalid: "Choose an available tooth status.",
  absent_fdi_is_scan_identity: "This FDI identity belongs to an accepted scan tooth.",
  absent_fdi_already_confirmed:
    "This FDI position already has a doctor-confirmed absent-tooth record.",
  absent_tooth_is_scan_identity:
    "An accepted Verify Teeth identity cannot be recorded as an absent tooth.",
  absent_tooth_already_confirmed: "This FDI position is already confirmed absent.",
  missing_requires_absent_confirmation:
    "Missing status requires separate doctor confirmation of the absent FDI position.",
  undo_unavailable: "Nothing to undo.",
  redo_unavailable: "Nothing to redo.",
  batch_empty: "Select at least one tooth.",
  network_error: "The server could not be reached. Check the connection and try again.",
  demo_dofs_not_clinical: "This demo does not assign clinical measurements.",
  demo_not_clinical: "This demo cannot create a clinical treatment plan.",
  demo_role_not_clinical: "Tooth status is not changed in this demo.",
  session_not_loaded: "The plan is still loading.",
  staging_not_current: "The stages changed; the latest plan is shown.",
  screen2_acceptance_changed: "Verify Teeth changed after this plan was created.",
};

export function clinicalMessage(code: string | null | undefined): string {
  if (!code) return "";
  return MESSAGES[code] ?? "The change could not be applied.";
}

/** What the doctor sees when the plan cannot be prepared or opened. */
export function openFailureMessage(code: string | null | undefined): string {
  switch (code) {
    case "screen2_not_accepted":
    case "screen2_review_changed":
    case "screen2_acceptance_changed":
      return "Verify Teeth is no longer accepted in its current form. Return to Verify Teeth, accept the teeth, and press Next again.";
    case "screen2_acceptance_missing":
      return "There is no plan for this case yet. Accept the teeth in Verify Teeth, then press Next.";
    case "binding_missing":
    case "binding_mismatch":
      return "The scan or segmentation no longer matches Verify Teeth. Return to Verify Teeth, review the current scans, and accept again.";
    case "identity_mismatch":
    case "identity_resolver_changed":
    case "unexpected_tooth_status":
      return "The accepted tooth identities no longer match the current segmentation. Recheck tooth numbering in Verify Teeth, accept again, and retry.";
    case "arch_frame_refused":
    case "arch_frame_gate_failed":
    case "tooth_frame_refused":
      return "A reliable tooth orientation could not be established from these scans. Recheck the scan and tooth numbering before trying again.";
    case "units_implausible":
      return "The scan size does not look like millimetres, so the plan was not created. Check the uploaded scans.";
    case "geometry_unavailable":
    case "geometry_manifest_invalid":
    case "geometry_blob_length":
    case "geometry_blob_hash_mismatch":
      return "The treatment-plan tooth geometry could not be verified. Check the connection, then try again.";
    case "session_exists":
      return "A treatment plan already exists for a different Verify Teeth review. Reopen that plan or resolve the review before replacing it.";
    case "network_error":
      return "The planning server could not be reached. Check that it is running, then try again.";
    case "client_error":
    case "snapshot_inconsistent":
    case "session_invalid":
    case "session_unreadable":
    case "http_500":
    case "http_502":
    case "http_503":
      return "The planning service could not assemble a consistent treatment plan. Retry once; if the problem continues, refresh the case and contact support.";
    case "http_404":
      return "The planning service is not available on the server. Restart the server, then try again.";
    case "case_not_found":
      return "This case could not be found on the server.";
    default:
      return "The treatment plan could not be opened.";
  }
}

const OPERATION_LABELS: Record<string, string> = {
  create: "Accepted start",
  numeric_edit: "Movement",
  increment_edit: "Movement",
  batch_edit: "Group movement",
  reset: "Reset",
  role_change: "Tooth status",
  restore: "Restored",
  undo: "Undo",
  redo: "Redo",
  convention_change: "Convention",
  frame_change: "Orientation",
  tooth_status_change: "Tooth status",
  absent_tooth_confirmation: "Doctor-confirmed absent tooth",
};

export function operationLabel(operation: string): string {
  return OPERATION_LABELS[operation] ?? "Change";
}

export function timeLabel(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
