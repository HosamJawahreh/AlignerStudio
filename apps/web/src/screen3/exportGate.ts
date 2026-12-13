/**
 * Whether the current treatment-plan revision may be exported.
 *
 * Export is allowed only when the existing validation view is current for this head
 * version and staging and that result has no blocking error, no warning, and no tooth
 * that still requires review. A warning or a REQUIRES_REVIEW tooth does not authorize
 * export. This is the same rule the treatment v2 export route enforces.
 */

import type { ExportAuthorization } from "./api";
import type { SessionSummary, ToothView } from "./types";
import type { ValidationView } from "./validationStatus";

export type ExportDenyReason =
  | "not_checked"
  | "pending"
  | "running"
  | "loading"
  | "failed"
  | "stale"
  | "mismatch"
  | "blocking_error"
  | "warning"
  | "requires_review"
  | "authorization_unavailable";

export interface ExportDecision {
  allowed: boolean;
  reason: ExportDenyReason | null;
}

const BLOCKING = new Set(["error", "invalid"]);

export function exportBlockMessage(reason: ExportDenyReason): string {
  switch (reason) {
    case "not_checked":
      return "Check this revision before export.";
    case "pending":
    case "running":
    case "loading":
      return "Check is still running.";
    case "failed":
      return "The check failed. Export stays closed.";
    case "stale":
    case "mismatch":
      return "This revision is not the checked plan.";
    case "blocking_error":
      return "The check found a blocking error.";
    case "warning":
      return "The check has a warning. Export stays closed.";
    case "requires_review":
      return "A tooth still needs review. Export stays closed.";
    case "authorization_unavailable":
      return "Export is blocked because no export-license authorization service is configured.";
  }
}

export function validateAuthoritativeExportResponse(
  response: ExportAuthorization,
  identity: {
    caseId: string;
    sessionId: string;
    versionId: string;
    stagingId: string;
  },
): "allowed" | "blocked" | "stale" {
  if (
    response.case_id !== identity.caseId ||
    response.session_id !== identity.sessionId ||
    response.version_id !== identity.versionId ||
    response.staging_id !== identity.stagingId
  ) {
    return "stale";
  }
  return response.allowed ? "allowed" : "blocked";
}

export function revisionNeedsReview(
  session: Pick<SessionSummary, "teeth_requiring_review"> | null,
  teeth: readonly Pick<ToothView, "requires_review">[] | null | undefined,
): boolean {
  return (
    (session?.teeth_requiring_review?.length ?? 0) > 0 ||
    (teeth?.some((tooth) => tooth.requires_review) ?? false)
  );
}

function deny(reason: ExportDenyReason): ExportDecision {
  return { allowed: false, reason };
}

function stageReason(stage: ValidationView["stages"][number]): ExportDenyReason | null {
  const status = (stage.status ?? "").toLowerCase();
  if (stage.errors.length > 0 || BLOCKING.has(status)) return "blocking_error";
  if (stage.findings.some((finding) => finding.kind === "collision")) return "blocking_error";
  if (status === "requires_review") return "requires_review";
  if (
    status === "warning" ||
    stage.findings.some((finding) => finding.kind === "contact" || finding.kind === "proximity")
  ) {
    return "warning";
  }
  if (status && status !== "pass") return "blocking_error";
  return null;
}

/** Allow export only for a current result with nothing but passing stages. */
export function exportGate(
  view: ValidationView,
  needsReview: boolean,
  overallStatus?: string | null,
  authorizationAvailable = false,
): ExportDecision {
  switch (view.state) {
    case "none":
      return deny("not_checked");
    case "pending":
      return deny("pending");
    case "running":
      return deny("running");
    case "loading":
      return deny("loading");
    case "error":
      return deny("failed");
    case "stale":
      return deny("stale");
    case "mismatch":
      return deny("mismatch");
    case "current":
      break;
    default:
      return deny("not_checked");
  }
  if (view.versionId && view.headVersionId && view.versionId !== view.headVersionId) {
    return deny("mismatch");
  }
  if (view.stagingId && view.headStagingId && view.stagingId !== view.headStagingId) {
    return deny("stale");
  }
  for (const stage of view.stages) {
    const reason = stageReason(stage);
    if (reason) return deny(reason);
  }
  if (needsReview) return deny("requires_review");
  const overall = (overallStatus ?? "").toLowerCase();
  if (overall && overall !== "pass") {
    if (BLOCKING.has(overall)) return deny("blocking_error");
    if (overall === "requires_review") return deny("requires_review");
    if (overall === "warning") return deny("warning");
    return deny("blocking_error");
  }
  if (!authorizationAvailable) return deny("authorization_unavailable");
  return { allowed: true, reason: null };
}

export function validationReportStatus(validation: object | null | undefined): string | null {
  if (!validation || !("result" in validation)) return null;
  const result = (validation as { result?: { status?: unknown } | null }).result;
  const status = result?.status;
  return typeof status === "string" ? status : null;
}
