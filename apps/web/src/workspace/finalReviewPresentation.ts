/**
 * UX-8 — Final doctor review presentation.
 * Decision desk language only. Clinical approval never automatic.
 */

import type {
  FinalReviewDocument,
  FinalReviewRecord,
  FinalReviewSection,
} from "@alignerstudio/contracts";
import { doctorizeLabel } from "./validationPresentation";

export type FinalReviewTopState =
  | "REVIEW_READY"
  | "NEEDS_CHANGES"
  | "APPROVED_FOR_PRODUCTION_REVIEW";

export type FinalDomainStatus = "READY" | "REVIEW" | "NOT_AVAILABLE" | "STALE";

export type FinalSummaryDomain =
  | "Segmentation"
  | "Setup"
  | "Staging"
  | "IPR"
  | "Attachments"
  | "Validation"
  | "Manufacturing readiness";

export interface FinalSummaryItem {
  id: FinalSummaryDomain;
  status: FinalDomainStatus;
  statusLabel: string;
  detail: string;
  focusWorkspace: "analysis" | "treatment-setup" | "staging" | "validation" | "production";
  focusAppliance?: "ipr" | "attachment" | null;
}

export interface FinalReviewDecisionSummary {
  topState: FinalReviewTopState;
  topLabel: string;
  headline: string;
  clinicalApproval: boolean;
  clinicalApprovalLabel: string;
  items: FinalSummaryItem[];
  canGrantClinicalApproval: boolean;
  grantBlockedReason: string | null;
  versionBinding: {
    reviewedVersion: number | null;
    setupVersion: string | number | null;
    stagingVersion: string | number | null;
    validationVersion: string | number | null;
    manufacturingPrepVersion: string | number | null;
  };
  latestComment: string | null;
  actor: string | null;
  timestamp: string | null;
  hasReview: boolean;
}

const DOMAIN_MAP: Record<string, FinalSummaryDomain | null> = {
  segmentation_review: "Segmentation",
  treatment_setup: "Setup",
  staging: "Staging",
  ipr_attachments_auxiliaries: "IPR",
  validation: "Validation",
  manufacturing_preparation: "Manufacturing readiness",
};

const STATUS_LABEL: Record<FinalDomainStatus, string> = {
  READY: "Ready",
  REVIEW: "Needs review",
  NOT_AVAILABLE: "Not available",
  STALE: "Stale",
};

function activeReview(document: FinalReviewDocument | null | undefined): FinalReviewRecord | null {
  const rows = document?.reviews ?? [];
  return rows.find((item) => item.review_id === document?.active_review_id) ?? rows.at(-1) ?? null;
}

function mapSectionState(state: string | null | undefined): FinalDomainStatus {
  const key = (state ?? "").toUpperCase();
  if (key.includes("STALE")) return "STALE";
  if (key.includes("NOT_AVAILABLE") || key.includes("UNAVAILABLE") || key.includes("INVALID")) {
    return "NOT_AVAILABLE";
  }
  if (key.includes("REQUIRES_REVIEW") || key.includes("REVIEW")) return "REVIEW";
  return "READY";
}

function focusFor(domain: FinalSummaryDomain): FinalSummaryItem["focusWorkspace"] {
  switch (domain) {
    case "Segmentation":
      return "analysis";
    case "Setup":
      return "treatment-setup";
    case "Staging":
    case "IPR":
    case "Attachments":
      return "staging";
    case "Validation":
      return "validation";
    case "Manufacturing readiness":
      return "production";
  }
}

function presentSection(section: FinalReviewSection): FinalSummaryItem | null {
  const mapped = DOMAIN_MAP[section.domain ?? ""];
  if (!mapped) return null;
  // Split IPR/attachments from combined appliances section into two presentation rows.
  const status = mapSectionState(section.state);
  const detail = doctorizeLabel(section.detail ?? section.state ?? "Needs review");
  if (mapped === "IPR") {
    return {
      id: "IPR",
      status,
      statusLabel: STATUS_LABEL[status],
      detail,
      focusWorkspace: "staging",
      focusAppliance: "ipr",
    };
  }
  return {
    id: mapped,
    status,
    statusLabel: STATUS_LABEL[status],
    detail,
    focusWorkspace: focusFor(mapped),
    focusAppliance: null,
  };
}

function ensureDomains(items: FinalSummaryItem[], sections: readonly FinalReviewSection[]): FinalSummaryItem[] {
  const byId = new Map(items.map((item) => [item.id, item]));
  const appliance = sections.find((item) => item.domain === "ipr_attachments_auxiliaries");
  if (appliance && !byId.has("Attachments")) {
    const status = mapSectionState(appliance.state);
    byId.set("Attachments", {
      id: "Attachments",
      status,
      statusLabel: STATUS_LABEL[status],
      detail: doctorizeLabel(appliance.detail ?? "Attachment records"),
      focusWorkspace: "staging",
      focusAppliance: "attachment",
    });
  }
  const order: FinalSummaryDomain[] = [
    "Segmentation",
    "Setup",
    "Staging",
    "IPR",
    "Attachments",
    "Validation",
    "Manufacturing readiness",
  ];
  return order.map((id) => {
    const existing = byId.get(id);
    if (existing) return existing;
    return {
      id,
      status: "NOT_AVAILABLE",
      statusLabel: "Not available",
      detail: "Not available for this case.",
      focusWorkspace: focusFor(id),
      focusAppliance: id === "IPR" ? "ipr" : id === "Attachments" ? "attachment" : null,
    };
  });
}

export function buildFinalReviewDecisionSummary(
  document: FinalReviewDocument | null | undefined,
): FinalReviewDecisionSummary {
  const review = activeReview(document);
  const sections = review?.sections ?? [];
  const presented = sections
    .map(presentSection)
    .filter((item): item is FinalSummaryItem => item != null);
  const items = ensureDomains(presented, sections);

  const decision = String(review?.doctor_decision ?? "");
  const finalState = String(review?.final_state ?? "NOT_AVAILABLE");
  const clinicalApproval = Boolean(
    document?.clinical_approval === true || review?.clinical_approval === true,
  );

  let topState: FinalReviewTopState;
  let topLabel: string;
  let headline: string;
  if (decision === "NEEDS_CHANGES") {
    topState = "NEEDS_CHANGES";
    topLabel = "Needs changes";
    headline = "Doctor requested changes. Upstream records were not silently modified.";
  } else if (decision === "APPROVED_FOR_PRODUCTION_REVIEW" || clinicalApproval) {
    topState = "APPROVED_FOR_PRODUCTION_REVIEW";
    topLabel = "Approved for production review";
    headline = clinicalApproval
      ? "Doctor granted clinical approval for the reviewed versions. This is not manufacturing readiness."
      : "Approved for production review. Clinical approval remains a separate explicit action.";
  } else if (finalState === "READY_FOR_DOCTOR_REVIEW" || decision === "READY_FOR_DOCTOR_REVIEW") {
    topState = "REVIEW_READY";
    topLabel = "Review ready";
    headline = "Case is ready for doctor review. Clinical approval is not automatic.";
  } else {
    topState = "NEEDS_CHANGES";
    topLabel = "Needs changes";
    headline = "Review prerequisites need attention before approval.";
  }

  const blocking = ["STALE", "NOT_AVAILABLE", "INVALID", "REQUIRES_REVIEW"].includes(finalState);
  const canGrant = Boolean(review) && !blocking && !clinicalApproval;
  const grantBlockedReason = clinicalApproval
    ? blocking
      ? "Prior clinical approval is recorded, but prerequisites are no longer current. This is not manufacturing readiness."
      : "Clinical approval is already recorded for this review."
    : blocking
      ? "Clinical approval is blocked while prerequisites are stale, unavailable, or still need review."
      : !review
        ? "Open a final review before granting clinical approval."
        : null;
  if (clinicalApproval && blocking) {
    headline =
      "Clinical approval was granted earlier, but case prerequisites are no longer current. Approval is not manufacturing readiness.";
  }

  const binding = (review as { version_binding?: Record<string, unknown> } | null)?.version_binding;
  const provenance = (review as { provenance?: Record<string, unknown> } | null)?.provenance;
  const actions = (review as { actions?: Array<Record<string, unknown>> } | null)?.actions ?? [];
  const latestComment =
    [...actions]
      .reverse()
      .find((item) => typeof item.comment === "string" && item.comment.trim())
      ?.comment ?? null;

  return {
    topState,
    topLabel,
    headline,
    clinicalApproval,
    clinicalApprovalLabel: clinicalApproval
      ? "Clinical approval granted"
      : "Clinical approval not granted",
    items,
    canGrantClinicalApproval: canGrant,
    grantBlockedReason,
    versionBinding: {
      reviewedVersion: review?.version ?? null,
      setupVersion: (binding?.setup_version as string | number | null | undefined) ?? null,
      stagingVersion: (binding?.staging_version as string | number | null | undefined) ?? null,
      validationVersion: (binding?.validation_version as string | number | null | undefined) ?? null,
      manufacturingPrepVersion:
        (binding?.manufacturing_prep_version as string | number | null | undefined) ?? null,
    },
    latestComment: typeof latestComment === "string" ? latestComment : null,
    actor: typeof provenance?.author_role === "string" ? provenance.author_role : null,
    timestamp: typeof provenance?.timestamp === "string" ? provenance.timestamp : null,
    hasReview: Boolean(review),
  };
}

export { activeReview };
