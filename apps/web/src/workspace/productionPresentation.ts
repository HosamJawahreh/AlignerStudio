/**
 * UX-7 — Manufacturing / production presentation helpers.
 * Doctor language only. Never fabricates shell / trim / undercut / thickness.
 */

import type {
  ManufacturingCapability,
  ManufacturingDocument,
  ManufacturingPreparation,
  ValidationDocument,
} from "@alignerstudio/contracts";
import type { ManufacturingBoundary, ProductionCadPayload, ReviewBundle } from "../review/types";
import { doctorizeLabel } from "./validationPresentation";

export type DoctorMfgStatus =
  | "READY"
  | "REVIEW"
  | "NOT_AVAILABLE"
  | "STALE"
  | "BLOCKED";

export type ProductionItemId =
  | "source"
  | "setup"
  | "staging"
  | "geometry"
  | "trim"
  | "shell"
  | "attachments"
  | "validation";

export interface ProductionReadinessItem {
  id: ProductionItemId;
  label: string;
  status: DoctorMfgStatus;
  statusLabel: string;
  detail: string;
  focusDomain: ProductionItemId;
}

export interface ProductionExportPreview {
  caseLabel: string;
  stageLabel: string;
  archLabel: string;
  geometryLabel: string;
  validationLabel: string;
  formatLabel: string;
}

export interface ProductionReviewSummary {
  headline: "Ready for manufacturing review" | "Blocked";
  status: DoctorMfgStatus;
  statusLabel: string;
  reasons: readonly { id: string; text: string; focus: ProductionItemId }[];
  items: ProductionReadinessItem[];
  stale: boolean;
  staleReason: string | null;
  exportPreview: ProductionExportPreview;
  technicalManifest: {
    freshness: string;
    readiness: string;
    shellGenerated: boolean;
    trimlineGenerated: boolean;
    undercutComputed: boolean;
    manufacturingReady: boolean;
    manufacturable: boolean;
    clinicallyApproved: boolean;
    method: string | null;
  };
  overlays: {
    trimline: "available" | "unavailable";
    shell: "available" | "unavailable";
    undercut: "available" | "unavailable";
    attachments: "available" | "unavailable";
  };
  clinicallyApproved: false;
  manufacturable: false;
}

const STATUS_LABEL: Record<DoctorMfgStatus, string> = {
  READY: "Ready",
  REVIEW: "Needs review",
  NOT_AVAILABLE: "Not available",
  STALE: "Stale",
  BLOCKED: "Blocked",
};

function activePreparation(document: ManufacturingDocument | null | undefined): ManufacturingPreparation | null {
  const rows = document?.preparations ?? [];
  return rows.find((item) => item.preparation_id === document?.active_preparation_id) ?? rows.at(-1) ?? null;
}

function mapCapabilityStatus(
  capability: ManufacturingCapability | null | undefined,
  options: { derivedMeansReview?: boolean } = {},
): { status: DoctorMfgStatus; detail: string } {
  if (!capability) {
    return { status: "NOT_AVAILABLE", detail: "Not available for this case." };
  }
  const state = String(capability.state ?? capability.truth_state ?? "NOT_AVAILABLE").toUpperCase();
  const detail = doctorizeLabel(capability.reason ?? capability.message ?? state);
  if (capability.fabricated) {
    return { status: "BLOCKED", detail: "Fabricated manufacturing geometry is not allowed." };
  }
  if (state.includes("STALE")) return { status: "STALE", detail };
  if (state.includes("BLOCK")) return { status: "BLOCKED", detail };
  if (state.includes("NOT_AVAILABLE") || state.includes("UNAVAILABLE")) {
    return { status: "NOT_AVAILABLE", detail: detail || "Not available for this case." };
  }
  if (state.includes("REQUIRES_REVIEW") || state.includes("DERIVED")) {
    return { status: "REVIEW", detail };
  }
  if (state.includes("READY") || state.includes("RECORDED") || state.includes("AVAILABLE")) {
    // Real manufacturing readiness is still review language — never printable certainty.
    return {
      status: options.derivedMeansReview === false ? "READY" : "REVIEW",
      detail,
    };
  }
  return { status: "NOT_AVAILABLE", detail };
}

function mapBoundary(status: string | null | undefined): DoctorMfgStatus {
  const key = (status ?? "").toLowerCase();
  if (key === "computed" || key === "available") return "READY";
  if (key === "warning" || key === "requires_review") return "REVIEW";
  if (key === "stale") return "STALE";
  return "NOT_AVAILABLE";
}

function mapValidation(document: ValidationDocument | null | undefined): {
  status: DoctorMfgStatus;
  detail: string;
} {
  if (!document?.reports?.length) {
    return { status: "NOT_AVAILABLE", detail: "Validation has not been run for this case." };
  }
  if (document.freshness === "stale") {
    return {
      status: "STALE",
      detail: doctorizeLabel(document.stale_reason ?? "Validation needs recompute."),
    };
  }
  const report =
    document.reports.find((item) => item.validation_id === document.active_report_id) ??
    document.reports.at(-1);
  const findings = report?.findings ?? [];
  if (findings.some((item) => item.blocking || item.severity === "error")) {
    return { status: "BLOCKED", detail: "Validation has items that need attention." };
  }
  if (findings.some((item) => item.state === "not_available" || item.state === "requires_review")) {
    return { status: "REVIEW", detail: "Validation findings need doctor review." };
  }
  return { status: "READY", detail: "Stored validation report is current. Not clinical approval." };
}

function item(
  id: ProductionItemId,
  label: string,
  status: DoctorMfgStatus,
  detail: string,
): ProductionReadinessItem {
  return {
    id,
    label,
    status,
    statusLabel: STATUS_LABEL[status],
    detail,
    focusDomain: id,
  };
}

export function buildProductionReviewSummary(input: {
  caseId?: string | null;
  arch?: string | null;
  stageIndex?: number | null;
  manufacturing?: ManufacturingDocument | null;
  validation?: ValidationDocument | null;
  bundle?: ReviewBundle | null;
}): ProductionReviewSummary {
  const manufacturing = input.manufacturing ?? null;
  const prep = activePreparation(manufacturing);
  const productionCad = input.bundle?.productionCad ?? null;
  const boundary = input.bundle?.manufacturingBoundary ?? null;
  const stale = manufacturing?.freshness === "stale" || productionCad?.freshness === "stale";
  const packageStale = manufacturing?.package_freshness === "stale";

  const sourceBound = Boolean(
    productionCad?.binding?.selected_stage_index != null ||
      productionCad?.binding?.source_kind ||
      prep?.selected_stage != null,
  );
  const setupBound = Boolean(
    productionCad?.binding?.treatment_setup_version_id || input.bundle?.treatmentSetup?.version_id,
  );
  const stagingBound = Boolean(
    productionCad?.binding?.staging_version_id || input.bundle?.smartStaging?.meta?.staging_version_id,
  );

  const geometryBoundary = mapBoundary(boundary?.stageModelExport);
  const geometryStatus: DoctorMfgStatus =
    geometryBoundary === "READY" && (input.bundle?.stages?.length ?? 0) > 0
      ? "READY"
      : geometryBoundary === "READY"
        ? "NOT_AVAILABLE"
        : geometryBoundary;

  const trimCap = mapCapabilityStatus(prep?.trimline);
  const shellCap = mapCapabilityStatus(prep?.shell, { derivedMeansReview: true });
  // Production CAD contract currently fixes these flags false; still gate on prep honesty.
  const trimlineGenerated = Boolean(
    (productionCad as { trimline_generated?: boolean } | null)?.trimline_generated,
  );
  const shellGenerated = Boolean(
    (productionCad as { shell_generated?: boolean } | null)?.shell_generated,
  );
  const undercutAvailable = Boolean(
    (productionCad as { undercut_computed?: boolean } | null)?.undercut_computed,
  );
  // Force honesty from production CAD flags — never upgrade fabricated absence.
  const trimStatus: DoctorMfgStatus =
    trimlineGenerated && trimCap.status !== "NOT_AVAILABLE" ? trimCap.status : "NOT_AVAILABLE";
  const shellStatus: DoctorMfgStatus = shellGenerated
    ? "REVIEW"
    : shellCap.status === "REVIEW"
      ? "REVIEW"
      : "NOT_AVAILABLE";
  const attachmentCap = mapCapabilityStatus(prep?.attachment_integration);
  const validation = mapValidation(input.validation);

  const items: ProductionReadinessItem[] = [
    item(
      "source",
      "Source",
      sourceBound ? "READY" : "NOT_AVAILABLE",
      sourceBound
        ? `Production source selected${prep?.selected_stage != null ? ` · stage ${prep.selected_stage}` : ""}.`
        : "Select a production source stage before manufacturing review.",
    ),
    item(
      "setup",
      "Setup",
      stale && setupBound ? "STALE" : setupBound ? "READY" : "NOT_AVAILABLE",
      setupBound
        ? stale
          ? "Setup binding is stale relative to manufacturing prep."
          : "Treatment setup is bound for production review."
        : "Treatment setup is not available for this production plan.",
    ),
    item(
      "staging",
      "Staging",
      stale && stagingBound ? "STALE" : stagingBound ? "READY" : "NOT_AVAILABLE",
      stagingBound
        ? stale
          ? "Staging binding needs recompute."
          : "Staging is bound for production review."
        : "Staging is not available for this production plan.",
    ),
    item(
      "geometry",
      "Geometry",
      geometryStatus,
      geometryStatus === "READY"
        ? "Stage model export is available."
        : "Stage geometry export is not available for this case.",
    ),
    item(
      "trim",
      "Trim",
      trimStatus,
      trimStatus === "NOT_AVAILABLE"
        ? "Trimline unavailable for this case."
        : trimCap.detail || "Trimline needs review.",
    ),
    item(
      "shell",
      "Shell",
      shellStatus,
      shellStatus === "NOT_AVAILABLE"
        ? "Shell generation unavailable."
        : "Derived shell geometry needs review. Not printable manufacturing output.",
    ),
    item(
      "attachments",
      "Attachments",
      attachmentCap.status,
      attachmentCap.status === "NOT_AVAILABLE"
        ? "Attachment manufacturing integration is not available for this case."
        : attachmentCap.detail,
    ),
    item("validation", "Validation", validation.status, validation.detail),
  ];

  const reasons: { id: string; text: string; focus: ProductionItemId }[] = [];
  for (const row of items) {
    if (row.status === "BLOCKED" || row.status === "STALE" || row.status === "NOT_AVAILABLE") {
      if (
        row.id === "trim" ||
        row.id === "shell" ||
        (row.id === "attachments" && row.status === "NOT_AVAILABLE")
      ) {
        // Soft unavailable manufacturing features — listed but do not alone force Blocked
        // unless geometry/source/setup/staging/validation are also missing.
        continue;
      }
      reasons.push({ id: row.id, text: row.detail, focus: row.focusDomain });
    }
    if (row.status === "BLOCKED") {
      reasons.push({ id: `${row.id}-block`, text: row.detail, focus: row.focusDomain });
    }
  }
  if (packageStale) {
    reasons.push({
      id: "package-stale",
      text: doctorizeLabel(manufacturing?.package_stale_reason ?? "Export package needs recompute."),
      focus: "geometry",
    });
  }
  if (stale) {
    reasons.unshift({
      id: "prep-stale",
      text: doctorizeLabel(manufacturing?.stale_reason ?? "Manufacturing preparation needs recompute."),
      focus: "setup",
    });
  }

  const hardBlocked =
    stale ||
    packageStale ||
    items.some((row) =>
      ["source", "setup", "staging", "geometry", "validation"].includes(row.id) &&
      (row.status === "BLOCKED" || row.status === "NOT_AVAILABLE" || row.status === "STALE"),
    ) ||
    items.some((row) => row.status === "BLOCKED");

  const headline = hardBlocked ? "Blocked" : "Ready for manufacturing review";
  const status: DoctorMfgStatus = hardBlocked
    ? stale || packageStale
      ? "STALE"
      : "BLOCKED"
    : items.some((row) => row.status === "REVIEW" || row.status === "NOT_AVAILABLE")
      ? "REVIEW"
      : "READY";

  const stageIndex =
    input.stageIndex ??
    prep?.selected_stage ??
    productionCad?.binding?.selected_stage_index ??
    null;

  return {
    headline,
    status,
    statusLabel: STATUS_LABEL[status],
    reasons: dedupeReasons(reasons),
    items,
    stale,
    staleReason: stale
      ? doctorizeLabel(manufacturing?.stale_reason ?? "Upstream records changed.")
      : null,
    exportPreview: {
      caseLabel: input.caseId ? String(input.caseId).slice(0, 12) : "—",
      stageLabel: stageIndex == null ? "Not selected" : `Stage ${stageIndex}`,
      archLabel: input.arch ? input.arch[0]!.toUpperCase() + input.arch.slice(1) : "—",
      geometryLabel: geometryStatus === "READY" ? "Stage models" : "Not available",
      validationLabel: STATUS_LABEL[validation.status],
      formatLabel: "ZIP package",
    },
    technicalManifest: {
      freshness: manufacturing?.freshness ?? productionCad?.freshness ?? "unavailable",
      readiness: prep?.readiness ?? "NOT_AVAILABLE",
      shellGenerated: Boolean(productionCad?.shell_generated),
      trimlineGenerated: Boolean(productionCad?.trimline_generated),
      undercutComputed: Boolean(undercutAvailable),
      manufacturingReady: Boolean(productionCad?.manufacturing_ready),
      manufacturable: Boolean(manufacturing?.manufacturable ?? prep?.manufacturable),
      clinicallyApproved: Boolean(manufacturing?.clinically_approved ?? prep?.clinically_approved),
      method: prep?.provenance?.method ?? null,
    },
    overlays: {
      trimline: trimStatus === "NOT_AVAILABLE" ? "unavailable" : "available",
      shell: shellStatus === "NOT_AVAILABLE" ? "unavailable" : "available",
      undercut: undercutAvailable ? "available" : "unavailable",
      attachments:
        attachmentCap.status === "NOT_AVAILABLE" || attachmentCap.status === "BLOCKED"
          ? "unavailable"
          : "available",
    },
    clinicallyApproved: false,
    manufacturable: false,
  };
}

function dedupeReasons(
  reasons: { id: string; text: string; focus: ProductionItemId }[],
): { id: string; text: string; focus: ProductionItemId }[] {
  const seen = new Set<string>();
  const out: typeof reasons = [];
  for (const reason of reasons) {
    const key = `${reason.focus}:${reason.text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(reason);
  }
  return out;
}

export function thicknessDisplay(
  prep: ManufacturingPreparation | null | undefined,
): { available: false; label: string } | { available: true; label: string; value: string } {
  const thickness = prep?.thickness;
  if (!thickness || thickness.state === "NOT_AVAILABLE" || thickness.truth_state === "NOT_AVAILABLE") {
    return { available: false, label: "Thickness unavailable for this case." };
  }
  if (thickness.value == null) {
    return { available: false, label: "Thickness unavailable for this case." };
  }
  return {
    available: true,
    label: "Thickness",
    value: String(thickness.value),
  };
}

export { doctorizeLabel, activePreparation };
export type { ManufacturingBoundary, ProductionCadPayload };
