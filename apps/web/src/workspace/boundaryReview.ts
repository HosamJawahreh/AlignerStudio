/**
 * Adjust Boundaries doctor review — UI-side helpers over the backend review.
 *
 * The backend `/boundaries/review` is the only acceptance rule. This module derives
 * identity, labels and messages; it never decides validity on its own.
 *
 * Identity is (arch, per-arch segmentation id). The merged viewer `instanceId` is a
 * display index that is unique across arches and must never address a boundary.
 */

import type {
  BoundaryJob,
  BoundaryReview,
  BoundaryReviewStatus,
  BoundaryReviewTooth,
} from "../api/client";

export type BoundaryArch = "upper" | "lower";

export interface BoundaryToothIdentity {
  arch: BoundaryArch;
  toothInstanceId: number;
}

export interface BoundaryIdentitySource {
  arch: BoundaryArch;
  archInstanceId?: number | null;
  toothRef?: string | null;
}

const TOOTH_REF = /^(upper|lower):instance:(-?\d+)$/;

/** Stable boundary identity for a segmented tooth, or null when it cannot be proven. */
export function boundaryToothIdentity(tooth: BoundaryIdentitySource | null | undefined): BoundaryToothIdentity | null {
  if (!tooth) return null;
  const parsed = tooth.toothRef ? TOOTH_REF.exec(tooth.toothRef) : null;
  if (parsed && parsed[1] !== tooth.arch) return null;
  const fromRef = parsed ? Number(parsed[2]) : null;
  const fromArch = typeof tooth.archInstanceId === "number" ? tooth.archInstanceId : null;
  if (fromArch !== null && fromRef !== null && fromArch !== fromRef) return null;
  const id = fromArch ?? fromRef;
  if (id === null || !Number.isInteger(id) || id < 0) return null;
  return { arch: tooth.arch, toothInstanceId: id };
}

export function boundaryReviewKey(identity: BoundaryToothIdentity): string {
  return `${identity.arch}:${identity.toothInstanceId}`;
}

export function reviewToothFor(
  review: BoundaryReview | null | undefined,
  identity: BoundaryToothIdentity | null,
): BoundaryReviewTooth | null {
  if (!review || !identity) return null;
  const arch = review.arches.find((item) => item.arch === identity.arch);
  return arch?.teeth.find((tooth) => tooth.tooth_instance_id === identity.toothInstanceId) ?? null;
}

export function reviewTeethByKey(review: BoundaryReview | null | undefined): Map<string, BoundaryReviewTooth> {
  const map = new Map<string, BoundaryReviewTooth>();
  for (const arch of review?.arches ?? []) {
    for (const tooth of arch.teeth) map.set(tooth.key, tooth);
  }
  return map;
}

export const BOUNDARY_STATUS_LABEL: Record<BoundaryReviewStatus, string> = {
  COMPUTED: "Computed",
  VALID: "Valid",
  INVALID: "Invalid",
  NEEDS_REVIEW: "Needs review",
  DOCTOR_ACCEPTED: "Accepted",
  DOCTOR_EDITED: "Edited",
  STALE: "Stale",
};

/** Overlay colours: distinct from the blue selection tint. */
export const BOUNDARY_STATUS_COLOR: Record<BoundaryReviewStatus, number> = {
  COMPUTED: 0x9aa3ad,
  VALID: 0xe0b44c,
  INVALID: 0xd9534f,
  NEEDS_REVIEW: 0xe08a3c,
  DOCTOR_ACCEPTED: 0x3fae6a,
  DOCTOR_EDITED: 0xc77dd8,
  STALE: 0x8a8f96,
};

export interface BoundaryReviewCounts {
  total: number;
  accepted: number;
  valid: number;
  needsReview: number;
  invalid: number;
  stale: number;
}

export function boundaryReviewCounts(review: BoundaryReview | null | undefined): BoundaryReviewCounts {
  const c = review?.gate.counts ?? {};
  return {
    total: c.total ?? 0,
    accepted: c.DOCTOR_ACCEPTED ?? 0,
    valid: c.VALID ?? 0,
    needsReview: (c.NEEDS_REVIEW ?? 0) + (c.DOCTOR_EDITED ?? 0),
    invalid: c.INVALID ?? 0,
    stale: c.STALE ?? 0,
  };
}

/** e.g. "Accepted 25 / 28 · Needs review 3". */
export function boundaryReviewSummary(review: BoundaryReview | null | undefined): string | null {
  if (!review) return null;
  const counts = boundaryReviewCounts(review);
  const parts = [`Accepted ${counts.accepted} / ${counts.total}`];
  if (counts.valid) parts.push(`Ready to accept ${counts.valid}`);
  if (counts.needsReview) parts.push(`Needs review ${counts.needsReview}`);
  if (counts.invalid) parts.push(`Invalid ${counts.invalid}`);
  if (counts.stale) parts.push(`Stale ${counts.stale}`);
  return parts.join(" · ");
}

/** Next-gate explanation using neutral labels only. Null when Next may proceed. */
export function boundaryGateMessage(review: BoundaryReview | null | undefined, limit = 4): string | null {
  if (!review) return "Boundaries are still being computed. Next is available after review.";
  if (review.gate.ready) return null;
  if (review.gate.not_computed_arches.length) {
    const names = review.gate.not_computed_arches.map((arch) => (arch === "upper" ? "Upper" : "Lower"));
    return `Boundaries are not computed yet for ${names.join(" and ")}.`;
  }
  const blocking = review.gate.blocking;
  const shown = blocking.slice(0, limit).map((item) => {
    const why =
      item.status === "VALID"
        ? "not accepted yet"
        : item.status === "NEEDS_REVIEW" || item.status === "DOCTOR_EDITED"
          ? "awaiting your review"
          : (item.messages[0] ?? BOUNDARY_STATUS_LABEL[item.status].toLowerCase());
    return `${item.label} (${why})`;
  });
  const more = blocking.length > limit ? ` and ${blocking.length - limit} more` : "";
  return `Next needs every boundary accepted. ${blocking.length} not accepted: ${shown.join("; ")}${more}.`;
}

export type DoneReviewingOutcome =
  | { kind: "accept"; tooth: BoundaryReviewTooth }
  | { kind: "already"; message: string }
  | { kind: "blocked"; message: string };

/** "Done Reviewing" on the selected tooth: accept it unchanged when allowed, else say why not. */
export function doneReviewingOutcome(
  review: BoundaryReview | null | undefined,
  identity: BoundaryToothIdentity | null,
): DoneReviewingOutcome {
  if (!review) return { kind: "blocked", message: "Boundaries are still being computed." };
  if (!identity) {
    return { kind: "blocked", message: "This tooth has no stable identity, so its boundary cannot be accepted." };
  }
  const tooth = reviewToothFor(review, identity);
  if (!tooth) return { kind: "blocked", message: "No boundary is available for this tooth." };
  switch (tooth.status) {
    case "DOCTOR_ACCEPTED":
      return { kind: "already", message: `${tooth.label} boundary is already accepted.` };
    case "VALID":
    case "NEEDS_REVIEW":
    case "DOCTOR_EDITED":
      return { kind: "accept", tooth };
    default:
      return {
        kind: "blocked",
        message: `${tooth.label} cannot be accepted: ${tooth.messages.join(" ") || BOUNDARY_STATUS_LABEL[tooth.status]}`,
      };
  }
}

export function canAcceptValid(review: BoundaryReview | null | undefined): boolean {
  return boundaryReviewCounts(review).valid > 0;
}

export function boundaryJobRunning(job: BoundaryJob | null | undefined): boolean {
  return job?.state === "processing";
}

/** "Computing boundaries… Upper ✓ Lower …" — straight from the job, never invented. */
export function boundaryJobText(job: BoundaryJob | null | undefined): string | null {
  if (!job) return null;
  if (job.state === "failed") {
    return `${job.message} ${job.error?.message ?? ""}`.trim();
  }
  return job.message;
}
