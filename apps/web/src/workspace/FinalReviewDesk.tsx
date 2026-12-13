/**
 * UX-8 — Compact Final Review + Approval decision desk.
 */

import { useState } from "react";
import type { FinalReviewDocument } from "@alignerstudio/contracts";
import {
  buildFinalReviewDecisionSummary,
  type FinalSummaryDomain,
  type FinalSummaryItem,
} from "./finalReviewPresentation";

export interface FinalReviewActionRequest {
  action: string;
  actor_role?: string;
  finding_id?: string;
  comment?: string;
  affected_domain?: string;
  affected_instance?: string;
  affected_stage_index?: number;
}

export interface FinalReviewDeskProps {
  document?: FinalReviewDocument | null;
  experienceMode: "doctor" | "technical";
  selectedDomain: FinalSummaryDomain | null;
  onSelectDomain: (item: FinalSummaryItem) => void;
  onAction: (request: FinalReviewActionRequest) => void;
}

const CHANGE_DOMAINS: FinalSummaryDomain[] = [
  "Segmentation",
  "Setup",
  "Staging",
  "IPR",
  "Attachments",
  "Validation",
  "Manufacturing readiness",
];

export function FinalReviewDesk({
  document = null,
  experienceMode,
  selectedDomain,
  onSelectDomain,
  onAction,
}: FinalReviewDeskProps): JSX.Element {
  const summary = buildFinalReviewDecisionSummary(document);
  const [comment, setComment] = useState("");
  const [changeDomain, setChangeDomain] = useState<FinalSummaryDomain>("Setup");
  const selected =
    summary.items.find((item) => item.id === selectedDomain) ?? summary.items[0] ?? null;

  return (
    <section
      className={`final-review-desk is-${summary.topState.toLowerCase()}`}
      data-testid="final-review-desk"
      data-state={summary.topState}
    >
      <header className="final-review-header">
        <span className="eyebrow">Final review</span>
        <h2 data-testid="final-review-top-state">{summary.topLabel}</h2>
        <p data-testid="final-review-headline">{summary.headline}</p>
        <p
          className="setup-tool-note"
          data-testid="final-review-clinical-approval"
          data-approved={summary.clinicalApproval ? "true" : "false"}
        >
          {summary.clinicalApprovalLabel}
        </p>
      </header>

      {!summary.hasReview ? (
        <button
          type="button"
          className="secondary-button"
          data-testid="final-review-open"
          onClick={() => onAction({ action: "open_review", actor_role: "doctor" })}
        >
          Open final review
        </button>
      ) : null}

      <ul className="final-review-summary-list" data-testid="final-review-summary-list">
        {summary.items.map((item) => (
          <li key={item.id} className={selected?.id === item.id ? "is-selected" : ""}>
            <button
              type="button"
              className="final-review-summary-button"
              data-testid={`final-summary-${item.id.toLowerCase().replaceAll(" ", "-")}`}
              onClick={() => onSelectDomain(item)}
            >
              <strong>{item.id}</strong>
              <span className={`final-status-chip is-${item.status.toLowerCase()}`}>
                {item.statusLabel}
              </span>
              <small>{item.detail}</small>
            </button>
          </li>
        ))}
      </ul>

      {selected ? (
        <div className="final-review-context" data-testid="final-review-context">
          <span className="eyebrow">{selected.id}</span>
          <strong>{selected.statusLabel}</strong>
          <p>{selected.detail}</p>
        </div>
      ) : null}

      <div className="final-review-actions" data-testid="final-review-actions">
        <button
          type="button"
          className="secondary-button"
          data-testid="final-accept-review"
          disabled={!summary.hasReview}
          onClick={() => onAction({ action: "accept_review", actor_role: "doctor" })}
        >
          Accept review
        </button>
        <button
          type="button"
          className="secondary-button"
          data-testid="final-approve-production"
          disabled={!summary.hasReview}
          onClick={() =>
            onAction({ action: "approve_for_production_review", actor_role: "doctor" })
          }
        >
          Approve for production review
        </button>
        <button
          type="button"
          className="secondary-button"
          data-testid="final-grant-clinical"
          disabled={!summary.canGrantClinicalApproval}
          title={summary.grantBlockedReason ?? "Explicit clinical approval"}
          onClick={() =>
            onAction({ action: "grant_clinical_approval", actor_role: "doctor" })
          }
        >
          Grant clinical approval
        </button>
      </div>
      {summary.grantBlockedReason ? (
        <p className="setup-tool-note" data-testid="final-grant-blocked">
          {summary.grantBlockedReason}
        </p>
      ) : null}

      <div className="final-review-change-form" data-testid="final-review-change-form">
        <span className="eyebrow">Request changes</span>
        <label>
          Domain
          <select
            data-testid="final-change-domain"
            value={changeDomain}
            onChange={(event) => setChangeDomain(event.target.value as FinalSummaryDomain)}
          >
            {CHANGE_DOMAINS.map((domain) => (
              <option key={domain} value={domain}>
                {domain}
              </option>
            ))}
          </select>
        </label>
        <label>
          Comment
          <textarea
            data-testid="final-change-comment"
            rows={2}
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            placeholder="Describe the required change"
          />
        </label>
        <div className="final-review-actions">
          <button
            type="button"
            className="secondary-button"
            data-testid="final-request-changes"
            disabled={!summary.hasReview || !comment.trim()}
            onClick={() => {
              onAction({
                action: "request_changes",
                actor_role: "doctor",
                affected_domain: changeDomain,
                comment: comment.trim(),
              });
              setComment("");
            }}
          >
            Request changes
          </button>
          <button
            type="button"
            className="secondary-button"
            data-testid="final-add-comment"
            disabled={!summary.hasReview || !comment.trim()}
            onClick={() => {
              onAction({
                action: "comment",
                actor_role: "doctor",
                comment: comment.trim(),
              });
              setComment("");
            }}
          >
            Add comment
          </button>
        </div>
      </div>

      <details className="final-review-provenance" data-testid="final-review-provenance">
        <summary>Review provenance</summary>
        <p data-testid="final-binding-review">
          Reviewed version: {summary.versionBinding.reviewedVersion ?? "—"}
        </p>
        <p data-testid="final-binding-setup">
          Setup version: {summary.versionBinding.setupVersion ?? "—"}
        </p>
        <p data-testid="final-binding-staging">
          Staging version: {summary.versionBinding.stagingVersion ?? "—"}
        </p>
        <p data-testid="final-binding-validation">
          Validation version: {summary.versionBinding.validationVersion ?? "—"}
        </p>
        <p data-testid="final-binding-mfg">
          Manufacturing-prep version: {summary.versionBinding.manufacturingPrepVersion ?? "—"}
        </p>
        {summary.actor ? <p>Actor: {summary.actor}</p> : null}
        {summary.timestamp ? <p>Timestamp: {summary.timestamp}</p> : null}
        {summary.latestComment ? <p>Latest comment: {summary.latestComment}</p> : null}
        {experienceMode === "technical" ? (
          <p className="setup-tool-note">
            Upstream records are never rewritten by final review actions.
          </p>
        ) : null}
      </details>

      <footer className="final-review-progression" data-testid="final-review-progression">
        <span className="eyebrow">Case readiness</span>
        <ul>
          {summary.items.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                className={selected?.id === item.id ? "is-selected" : undefined}
                data-testid={`final-progress-${item.id.toLowerCase().replaceAll(" ", "-")}`}
                onClick={() => onSelectDomain(item)}
              >
                <span>{item.id}</span>
                <span className={`final-status-chip is-${item.status.toLowerCase()}`}>
                  {item.statusLabel}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </footer>
    </section>
  );
}
