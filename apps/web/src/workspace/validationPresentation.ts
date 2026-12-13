/**
 * UX-6 — Validation / clinical review presentation helpers.
 * Doctor language only. No second validation engine. No clinical approval invent.
 */

import type {
  ValidationDocument,
  ValidationFinding,
  ValidationReport,
} from "@alignerstudio/contracts";

export type DoctorReviewStatus =
  | "READY"
  | "REVIEW"
  | "NEEDS_ATTENTION"
  | "NOT_AVAILABLE"
  | "STALE";

export type FindingSeverityBand = "errors" | "warnings" | "unavailable" | "info";

export type AffectedArea =
  | "Segmentation"
  | "Setup"
  | "Staging"
  | "IPR"
  | "Attachments"
  | "Manufacturing"
  | "Occlusion"
  | "Source"
  | "Movement"
  | "Anatomy"
  | "Other";

export interface PresentedFinding {
  id: string;
  severityBand: FindingSeverityBand;
  severityLabel: string;
  title: string;
  explanation: string;
  area: AffectedArea;
  toothKey: string | null;
  stageIndex: number | null;
  arch: string | null;
  actionKind: "acknowledge" | "review" | "none";
  actionLabel: string | null;
  unavailableReason: string | null;
  blocking: boolean;
  stateLabel: string;
  /** Technical Mode only. */
  ruleId: string | null;
  domainRaw: string | null;
}

export interface AreaSummary {
  area: AffectedArea;
  count: number;
  worst: FindingSeverityBand | "clear";
}

export interface ValidationReviewSummary {
  status: DoctorReviewStatus;
  statusLabel: string;
  headline: string;
  errorCount: number;
  warningCount: number;
  unavailableCount: number;
  areas: AreaSummary[];
  stale: boolean;
  staleReason: string | null;
  clinicallyApproved: false;
  hasReport: boolean;
  findings: PresentedFinding[];
  changedNote: string | null;
}

const DOMAIN_TO_AREA: Record<string, AffectedArea> = {
  segmentation: "Segmentation",
  anatomy: "Anatomy",
  setup: "Setup",
  movement: "Movement",
  staging: "Staging",
  ipr: "IPR",
  attachment: "Attachments",
  attachments: "Attachments",
  occlusion: "Occlusion",
  manufacturing: "Manufacturing",
  source: "Source",
};

import { doctorizeLabel } from "./doctorTerminology";

export { doctorizeLabel };

export function mapDomainToArea(domain: string | null | undefined): AffectedArea {
  if (!domain) return "Other";
  return DOMAIN_TO_AREA[domain.trim().toLowerCase()] ?? "Other";
}

export function mapFindingSeverity(finding: ValidationFinding): FindingSeverityBand {
  if (finding.state === "not_available" || finding.state === "unavailable") return "unavailable";
  if (finding.blocking || finding.severity === "error") return "errors";
  if (finding.severity === "warning" || finding.state === "stale" || finding.state === "requires_review") {
    return "warnings";
  }
  if (finding.severity === "info") return "info";
  return "warnings";
}

export function severityBandLabel(band: FindingSeverityBand): string {
  switch (band) {
    case "errors":
      return "Errors";
    case "warnings":
      return "Warnings";
    case "unavailable":
      return "Unavailable";
    case "info":
      return "Info";
  }
}

export function doctorStateLabel(state: string | null | undefined): string {
  const key = (state ?? "").trim().toLowerCase();
  if (key === "stale") return "Needs recompute";
  if (key === "requires_review" || key === "review_required") return "Needs review";
  if (key === "not_available" || key === "unavailable") return "Not available for this case";
  if (key === "pass" || key === "ok" || key === "current") return "Ready";
  return doctorizeLabel(state);
}

export function activeValidationReport(
  document: ValidationDocument | null | undefined,
): ValidationReport | null {
  const reports = document?.reports ?? [];
  return reports.find((item) => item.validation_id === document?.active_report_id) ?? reports.at(-1) ?? null;
}

export function presentFinding(finding: ValidationFinding, index: number): PresentedFinding {
  const band = mapFindingSeverity(finding);
  const area = mapDomainToArea(finding.domain);
  const unavailable = band === "unavailable";
  const title = doctorizeLabel(finding.title ?? finding.rule_id ?? "Finding");
  const explanation = doctorizeLabel(
    finding.remediation ??
      (unavailable
        ? "This check is not available for this case. Unavailable is not a pass."
        : "Review this finding before continuing."),
  );
  const toothKey = finding.affected?.instance_id ? String(finding.affected.instance_id) : null;
  const stageIndex =
    finding.affected?.stage_index != null && Number.isFinite(finding.affected.stage_index)
      ? Number(finding.affected.stage_index)
      : null;
  const canAck = Boolean(finding.finding_id) && !unavailable;
  return {
    id: finding.finding_id ?? `finding-${index}`,
    severityBand: band,
    severityLabel: severityBandLabel(band),
    title,
    explanation,
    area,
    toothKey,
    stageIndex,
    arch: finding.affected?.arch ?? null,
    actionKind: canAck ? "acknowledge" : unavailable ? "none" : "review",
    actionLabel: canAck ? "Acknowledge" : unavailable ? null : "Review",
    unavailableReason: unavailable
      ? doctorizeLabel(finding.remediation ?? "Not available for this case")
      : null,
    blocking: Boolean(finding.blocking),
    stateLabel: doctorStateLabel(finding.state),
    ruleId: finding.rule_id ?? null,
    domainRaw: finding.domain ?? null,
  };
}

function worstBand(a: FindingSeverityBand | "clear", b: FindingSeverityBand): FindingSeverityBand | "clear" {
  const rank = { errors: 3, warnings: 2, unavailable: 2, info: 1, clear: 0 };
  return rank[b] > rank[a] ? b : a;
}

export function buildValidationReviewSummary(
  document: ValidationDocument | null | undefined,
): ValidationReviewSummary {
  const report = activeValidationReport(document);
  const stale = document?.freshness === "stale";
  const findings = (report?.findings ?? []).map(presentFinding);
  const errorCount = findings.filter((f) => f.severityBand === "errors").length;
  const warningCount = findings.filter((f) => f.severityBand === "warnings").length;
  const unavailableCount = findings.filter((f) => f.severityBand === "unavailable").length;

  const areaMap = new Map<AffectedArea, AreaSummary>();
  const seedAreas: AffectedArea[] = [
    "Segmentation",
    "Setup",
    "Staging",
    "IPR",
    "Attachments",
    "Manufacturing",
  ];
  for (const area of seedAreas) {
    areaMap.set(area, { area, count: 0, worst: "clear" });
  }
  for (const finding of findings) {
    const current = areaMap.get(finding.area) ?? { area: finding.area, count: 0, worst: "clear" as const };
    current.count += 1;
    current.worst = worstBand(current.worst, finding.severityBand);
    areaMap.set(finding.area, current);
  }
  // Domain states without findings still surface as area attention.
  for (const [domain, value] of Object.entries(report?.domains ?? {})) {
    const area = mapDomainToArea(domain);
    const current = areaMap.get(area) ?? { area, count: 0, worst: "clear" as const };
    const state = (value.state ?? "").toLowerCase();
    if (state.includes("stale") || state.includes("requires_review") || state.includes("error")) {
      current.worst = worstBand(current.worst, "warnings");
      if (current.count === 0) current.count = value.finding_count ?? 1;
    } else if (state.includes("not_available") || state.includes("unavailable")) {
      current.worst = worstBand(current.worst, "unavailable");
      if (current.count === 0) current.count = value.finding_count ?? 1;
    }
    areaMap.set(area, current);
  }

  const areas = [...areaMap.values()].filter((item) => seedAreas.includes(item.area) || item.count > 0);

  let status: DoctorReviewStatus;
  let statusLabel: string;
  let headline: string;
  if (!report) {
    status = "NOT_AVAILABLE";
    statusLabel = "Not available";
    headline = "Validation has not been run for this case.";
  } else if (stale) {
    status = "STALE";
    statusLabel = "Needs recompute";
    headline = "Stored validation needs recompute after upstream changes.";
  } else if (errorCount > 0) {
    status = "NEEDS_ATTENTION";
    statusLabel = "Needs attention";
    headline = "Errors require attention before doctor review is complete.";
  } else if (warningCount > 0 || unavailableCount > 0) {
    status = "REVIEW";
    statusLabel = "Ready for review";
    headline =
      unavailableCount > 0
        ? "Some checks are unavailable. Unavailable is not a pass — review remaining items."
        : "Findings need doctor review. This is not clinical approval.";
  } else {
    status = "READY";
    statusLabel = "Ready for review";
    headline = "No blocking findings in the stored report. Clinical approval remains manual.";
  }

  // Never claim READY/PASS when unavailable or review items remain.
  if (status === "READY" && (unavailableCount > 0 || warningCount > 0)) {
    status = "REVIEW";
    statusLabel = "Ready for review";
  }

  return {
    status,
    statusLabel,
    headline,
    errorCount,
    warningCount,
    unavailableCount,
    areas,
    stale,
    staleReason: stale
      ? doctorizeLabel(document?.stale_reason ?? "Upstream records changed.")
      : null,
    clinicallyApproved: false,
    hasReport: Boolean(report),
    findings,
    changedNote: stale
      ? "Changed since last review — recompute validation."
      : document?.acknowledgements?.length
        ? `${document.acknowledgements.length} acknowledgement(s) recorded.`
        : null,
  };
}

export function findingsByBand(
  findings: readonly PresentedFinding[],
  band: FindingSeverityBand,
): PresentedFinding[] {
  return findings.filter((item) => item.severityBand === band);
}

export function resolveFindingToothKey(
  finding: PresentedFinding,
  teeth: readonly { toothRef?: string | null; instanceId?: number | null }[],
): string | null {
  if (!finding.toothKey) return null;
  const key = finding.toothKey;
  const match = teeth.find(
    (tooth) =>
      tooth.toothRef === key ||
      String(tooth.instanceId) === key ||
      tooth.toothRef?.endsWith(`:${key}`) ||
      tooth.toothRef?.endsWith(`instance:${key}`),
  );
  return match?.toothRef ?? key;
}
