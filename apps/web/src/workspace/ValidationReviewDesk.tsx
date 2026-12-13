/**
 * UX-6 — Compact doctor validation / clinical review desk.
 * Decision surface only. Technical provenance stays behind Details.
 */

import type { ValidationDocument } from "@alignerstudio/contracts";
import {
  buildValidationReviewSummary,
  findingsByBand,
  type DoctorReviewStatus,
  type FindingSeverityBand,
  type PresentedFinding,
} from "./validationPresentation";

export interface ValidationActionRequest {
  action: string;
  actor_role?: string;
  finding_id?: string;
  review_state?: string;
  comment?: string;
}

export interface ValidationReviewDeskProps {
  document?: ValidationDocument | null;
  experienceMode: "doctor" | "technical";
  selectedFindingId: string | null;
  severityFilter: FindingSeverityBand | "all";
  onSeverityFilter: (band: FindingSeverityBand | "all") => void;
  onSelectFinding: (finding: PresentedFinding) => void;
  onAction: (request: ValidationActionRequest) => void;
  onCorrect?: (finding: PresentedFinding) => void;
}

function statusClass(status: DoctorReviewStatus): string {
  return `is-${status.toLowerCase().replaceAll("_", "-")}`;
}

export function ValidationReviewDesk({
  document = null,
  experienceMode,
  selectedFindingId,
  severityFilter,
  onSeverityFilter,
  onSelectFinding,
  onAction,
  onCorrect,
}: ValidationReviewDeskProps): JSX.Element {
  const summary = buildValidationReviewSummary(document);
  const selected =
    summary.findings.find((item) => item.id === selectedFindingId) ?? summary.findings[0] ?? null;
  const visible =
    severityFilter === "all"
      ? summary.findings
      : findingsByBand(summary.findings, severityFilter);

  return (
    <section
      className={`validation-review-desk ${statusClass(summary.status)}`}
      data-testid="validation-review-desk"
      data-status={summary.status}
    >
      <header className="validation-review-header">
        <span className="eyebrow">Review status</span>
        <h2 data-testid="validation-review-status">{summary.statusLabel}</h2>
        <p data-testid="validation-review-headline">{summary.headline}</p>
        <p className="setup-tool-note" data-testid="validation-no-clinical-approval">
          Clinical approval is manual. This desk does not approve the case.
        </p>
      </header>

      {summary.stale ? (
        <div className="validation-stale-banner" data-testid="validation-stale-banner">
          <strong>Needs recompute</strong>
          <p>{summary.staleReason}</p>
          <button
            type="button"
            className="secondary-button"
            data-testid="validation-recompute"
            onClick={() => onAction({ action: "evaluate", actor_role: "doctor" })}
          >
            Recompute
          </button>
        </div>
      ) : null}

      {summary.changedNote ? (
        <p className="setup-tool-note" data-testid="validation-changed-note">
          {summary.changedNote}
        </p>
      ) : null}

      <div className="validation-severity-row" role="group" aria-label="Finding severity">
        {(
          [
            ["all", "All", summary.findings.length],
            ["errors", "Errors", summary.errorCount],
            ["warnings", "Warnings", summary.warningCount],
            ["unavailable", "Unavailable", summary.unavailableCount],
          ] as const
        ).map(([band, label, count]) => (
          <button
            key={band}
            type="button"
            className={`setup-tool-chip${severityFilter === band ? " is-active" : ""}`}
            data-testid={`validation-filter-${band}`}
            aria-pressed={severityFilter === band}
            onClick={() => onSeverityFilter(band)}
          >
            {label} {count}
          </button>
        ))}
      </div>

      <div className="validation-area-row" data-testid="validation-affected-areas">
        <span className="eyebrow">Affected areas</span>
        <ul>
          {summary.areas.map((area) => (
            <li
              key={area.area}
              data-testid={`validation-area-${area.area.toLowerCase()}`}
              className={area.worst === "clear" ? "is-quiet" : "is-attention"}
            >
              <strong>{area.area}</strong>
              <small>
                {area.worst === "clear"
                  ? "Clear"
                  : area.worst === "errors"
                    ? "Needs attention"
                    : area.worst === "unavailable"
                      ? "Not available"
                      : "Needs review"}
                {area.count ? ` · ${area.count}` : ""}
              </small>
            </li>
          ))}
        </ul>
      </div>

      <ul className="validation-finding-list" data-testid="validation-finding-list">
        {visible.length === 0 ? (
          <li className="setup-tool-note" data-testid="validation-findings-empty">
            {summary.hasReport
              ? "No findings in this filter."
              : "Run validation to record what can and cannot be checked."}
          </li>
        ) : (
          visible.map((finding) => {
            const active = finding.id === (selected?.id ?? selectedFindingId);
            return (
              <li key={finding.id} className={active ? "is-selected" : ""}>
                <button
                  type="button"
                  className="validation-finding-button"
                  data-testid={`validation-finding-${finding.id}`}
                  onClick={() => onSelectFinding(finding)}
                >
                  <span className={`validation-severity-tag is-${finding.severityBand}`}>
                    {finding.severityLabel}
                  </span>
                  <strong>{finding.title}</strong>
                  <small>
                    {finding.area}
                    {finding.stageIndex != null ? ` · Stage ${finding.stageIndex}` : ""}
                    {finding.arch ? ` · ${finding.arch}` : ""}
                  </small>
                </button>
              </li>
            );
          })
        )}
      </ul>

      {selected ? (
        <div className="validation-finding-context" data-testid="validation-finding-context">
          <span className="eyebrow">Selected finding</span>
          <strong data-testid="validation-context-title">{selected.title}</strong>
          <p data-testid="validation-context-explanation">{selected.explanation}</p>
          <small data-testid="validation-context-meta">
            {selected.stateLabel}
            {selected.stageIndex != null ? ` · Stage ${selected.stageIndex}` : ""}
            {selected.toothKey && experienceMode === "technical"
              ? ` · ${selected.toothKey}`
              : ""}
          </small>
          <div className="validation-finding-actions">
            {selected.actionKind === "acknowledge" ? (
              <button
                type="button"
                className="secondary-button"
                data-testid="validation-ack-selected"
                onClick={() =>
                  onAction({
                    action: "acknowledge",
                    actor_role: "doctor",
                    finding_id: selected.id,
                    review_state: "acknowledged",
                    comment: "Seen by the doctor",
                  })
                }
              >
                Acknowledge
              </button>
            ) : null}
            {selected.actionKind === "review" || onCorrect ? (
              <button
                type="button"
                className="secondary-button"
                data-testid="validation-correct-selected"
                onClick={() => onCorrect?.(selected)}
                disabled={!onCorrect}
              >
                {onCorrect ? "Review / Correct" : "Review"}
              </button>
            ) : null}
            {selected.actionKind === "none" ? (
              <p className="setup-tool-note" data-testid="validation-action-unavailable">
                {selected.unavailableReason ?? "No correction is available for this finding."}
              </p>
            ) : null}
          </div>
          {experienceMode === "technical" ? (
            <details className="validation-technical-details" data-testid="validation-technical-details">
              <summary>Technical details</summary>
              <p>Rule: {selected.ruleId ?? "—"}</p>
              <p>Domain: {selected.domainRaw ?? "—"}</p>
              <p>Tooth key: {selected.toothKey ?? "—"}</p>
            </details>
          ) : null}
        </div>
      ) : null}

      <div className="validation-desk-actions">
        <button
          type="button"
          className="secondary-button"
          data-testid="validation-run"
          onClick={() => onAction({ action: "evaluate", actor_role: "doctor" })}
        >
          {summary.hasReport ? "Run again" : "Run validation"}
        </button>
      </div>

      {experienceMode === "technical" ? (
        <details className="validation-technical-details" data-testid="validation-report-technical">
          <summary>Report provenance</summary>
          <p data-testid="validation-tech-freshness">Freshness: {document?.freshness ?? "—"}</p>
          <p data-testid="validation-tech-approved">
            clinically_approved: {String(document?.clinically_approved ?? false)}
          </p>
        </details>
      ) : null}
    </section>
  );
}
