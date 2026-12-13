import { dofReviewPending } from "./clinicalText";
import { DOF_FIELDS } from "./movement";
import type { ConventionConfig, ToothView } from "./types";

/** Short status chip for a tooth that is not freely movable; null for an active tooth. */
export function toothStatusChip(
  tooth: Pick<ToothView, "role" | "requires_review">,
): { label: string; tone: "muted" | "locked" | "review" } | null {
  if (tooth.role === "EXCLUDED") return { label: "Not planned", tone: "muted" };
  if (tooth.requires_review) return { label: "Needs review", tone: "review" };
  if (tooth.role === "LOCKED") return { label: "Locked", tone: "locked" };
  if (tooth.role === "PASSIVE") return { label: "Not moving", tone: "muted" };
  return null;
}

/** One quiet line, shown only while a sign convention still awaits a clinical decision. */
export function ReviewPendingNote({ config }: { config: ConventionConfig | null }) {
  const pending = DOF_FIELDS.some((field) => dofReviewPending(field, config));
  if (!pending) return null;
  return (
    <p className="s3-review-note" data-testid="inspector-convention">
      <span className="s3-review-dot" aria-hidden="true" /> Sign convention for tip, torque and
      rotation: clinical review pending.
    </p>
  );
}
