import type { FinalReviewDocument, FinalReviewRecord } from "@alignerstudio/contracts";

interface FinalReviewRequest {
  action: string;
  actor_role?: string;
  finding_id?: string;
  comment?: string;
}

interface FinalReviewPanelProps {
  document?: FinalReviewDocument | null;
  onAction: (request: FinalReviewRequest) => void;
}

function activeReview(document?: FinalReviewDocument | null): FinalReviewRecord | null {
  const rows = document?.reviews ?? [];
  return rows.find((item) => item.review_id === document?.active_review_id) ?? rows.at(-1) ?? null;
}

export function FinalReviewPanel({ document, onAction }: FinalReviewPanelProps) {
  const review = activeReview(document);
  const sections = review?.sections ?? [];
  const findings = review?.findings ?? [];
  const unavailable = sections.filter((item) => item.state === "NOT_AVAILABLE").length;
  const needsReview = sections.filter((item) => item.state === "REQUIRES_REVIEW").length;
  const stale = sections.filter((item) => item.state === "STALE").length;
  const current = sections.filter((item) => item.blocks === false).length;
  const finding = findings[0];

  return (
    <section className="analysis-section" data-testid="final-review-panel">
      <h3 className="eyebrow">Final doctor review</h3>
      <p data-testid="final-review-summary">
        {review?.summary ??
          "Final state: NOT_AVAILABLE. Open a review to summarize the stored case. This is not clinical approval."}
      </p>
      <p data-testid="final-review-state">
        Final state: {review?.final_state ?? "NOT_AVAILABLE"}. Doctor decision: {review?.doctor_decision ?? "none"}.
      </p>
      <p data-testid="final-review-counts">
        {current} current, {needsReview} require review, {unavailable} unavailable, {stale} stale, {findings.length}{" "}
        blocking.
      </p>
      <p data-testid="final-review-reopen">
        Re-verification {review?.reopen?.verification_state ?? "NOT_AVAILABLE"}. Package integrity{" "}
        {review?.reopen?.package_state ?? "NOT_AVAILABLE"}.
      </p>
      <p data-testid="final-review-claim">
        Clinical approval {review?.clinical_approval ? "claimed" : "false"}. Manufacturable{" "}
        {review?.manufacturable ? "claimed" : "false"}.
      </p>
      <ul data-testid="final-review-findings">
        {findings.length === 0 ? <li>No blocking findings.</li> : null}
        {findings.map((item) => (
          <li key={item.finding_id ?? item.rule_id}>
            {item.domain}: {item.state}. {item.title}
          </li>
        ))}
      </ul>
      <button type="button" onClick={() => onAction({ action: "open_review", actor_role: "doctor" })}>
        Open final review
      </button>
      <button
        type="button"
        onClick={() =>
          onAction({ action: "acknowledge_finding", actor_role: "doctor", finding_id: finding?.finding_id })
        }
      >
        Acknowledge finding
      </button>
      <button
        type="button"
        onClick={() => onAction({ action: "resolve_finding", actor_role: "doctor", finding_id: finding?.finding_id })}
      >
        Resolve finding
      </button>
      <button
        type="button"
        onClick={() => onAction({ action: "reopen_finding", actor_role: "doctor", finding_id: finding?.finding_id })}
      >
        Reopen finding
      </button>
      <button
        type="button"
        onClick={() =>
          onAction({
            action: "comment",
            actor_role: "doctor",
            finding_id: finding?.finding_id,
            comment: "Doctor comment",
          })
        }
      >
        Add doctor comment
      </button>
      <button
        type="button"
        onClick={() => onAction({ action: "mark_ready_for_doctor_review", actor_role: "doctor" })}
      >
        Mark ready for doctor review
      </button>
      <button
        type="button"
        onClick={() => onAction({ action: "approve_for_production_review", actor_role: "doctor" })}
      >
        Approve for production review
      </button>
    </section>
  );
}
