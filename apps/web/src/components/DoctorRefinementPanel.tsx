import type { RefinementDocument, ValidationDocument } from "@alignerstudio/contracts";

interface RefinementRequest {
  action: string;
  actor_role?: string;
  finding_id?: string;
  review_state?: string;
  comment?: string;
}

interface DoctorRefinementPanelProps {
  document?: RefinementDocument | null;
  validation?: ValidationDocument | null;
  onAction: (request: RefinementRequest) => void;
  stagingFreshness?: string | null;
  onRegenerateStaging?: () => void;
}

const REVIEW_STATES = [
  ["OPEN", "Open"],
  ["IN_REVIEW", "In review"],
  ["NEEDS_CORRECTION", "Needs correction"],
  ["READY_FOR_DOCTOR_REVIEW", "Ready for doctor review"],
  ["APPROVED_FOR_PRODUCTION_REVIEW", "Approved for production review"],
] as const;

export function DoctorRefinementPanel({
  document,
  validation,
  onAction,
  stagingFreshness = null,
  onRegenerateStaging,
}: DoctorRefinementPanelProps) {
  const report = validation?.reports?.find((item) => item.validation_id === validation.active_report_id);
  const findings = report?.findings ?? [];
  const finding = findings[0];
  const stale = document?.stale_dependents ?? [];
  const review = document?.review_state ?? "OPEN";
  const corrections = document?.corrections ?? [];
  const actions = document?.actions ?? [];

  return (
    <section className="analysis-section doctor-refinement-desk" data-testid="doctor-refinement-panel">
      <h3 className="eyebrow">Doctor refinement</h3>
      <p data-testid="refinement-review-state">
        Review state: <strong>{review.replaceAll("_", " ")}</strong>. Not clinical approval.
      </p>

      <div className="refinement-state-row" role="group" aria-label="Review state">
        {REVIEW_STATES.map(([state, label]) => (
          <button
            key={state}
            type="button"
            className={`setup-tool-chip${review === state ? " is-active" : ""}`}
            data-testid={`refinement-state-${state}`}
            aria-pressed={review === state}
            onClick={() => onAction({ action: "set_review_state", review_state: state, actor_role: "doctor" })}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="refinement-stale-block" data-testid="refinement-stale">
        {stale.length || stagingFreshness === "stale" ? (
          <>
            <strong>STALE</strong>
            <p>
              {stale.length
                ? `Dependents need recompute: ${stale.join(", ")}.`
                : "Staging is stale relative to the current setup."}
            </p>
            {onRegenerateStaging && (stale.includes("staging") || stagingFreshness === "stale") ? (
              <button
                type="button"
                className="secondary-button"
                data-testid="refinement-recompute-staging"
                onClick={onRegenerateStaging}
              >
                Recompute staging
              </button>
            ) : null}
          </>
        ) : (
          <p>No dependent records were marked stale by this session.</p>
        )}
      </div>

      <div className="refinement-findings" data-testid="refinement-findings">
        <span className="eyebrow">Findings</span>
        {findings.length === 0 ? (
          <p className="setup-tool-note">No validation findings on the active report.</p>
        ) : (
          <ul>
            {findings.slice(0, 6).map((item) => (
              <li key={item.finding_id ?? item.title ?? Math.random()}>
                <strong>{item.title ?? item.rule_id ?? "Finding"}</strong>
                {item.state ? <small> · {item.state}</small> : null}
              </li>
            ))}
          </ul>
        )}
        <button
          type="button"
          data-testid="refinement-acknowledge"
          disabled={!finding?.finding_id}
          onClick={() =>
            onAction({
              action: "acknowledge",
              finding_id: finding?.finding_id,
              comment: "Doctor acknowledged this finding.",
              actor_role: "doctor",
            })
          }
        >
          Acknowledge first finding
        </button>
      </div>

      <details className="refinement-history" data-testid="refinement-history">
        <summary>
          History
          {actions.length + corrections.length > 0 ? ` (${actions.length + corrections.length})` : ""}
        </summary>
        {actions.length === 0 && corrections.length === 0 ? (
          <p className="setup-tool-note">No refinement actions recorded yet.</p>
        ) : (
          <ul>
            {actions.slice(-8).map((item, index) => (
              <li key={`a-${index}`} data-testid={`refinement-action-${index}`}>
                {(item as { action?: string }).action ?? "action"}
                {(item as { timestamp?: string }).timestamp
                  ? ` · ${(item as { timestamp?: string }).timestamp}`
                  : ""}
                {(item as { actor_role?: string }).actor_role
                  ? ` · ${(item as { actor_role?: string }).actor_role}`
                  : ""}
              </li>
            ))}
            {corrections.slice(-8).map((item, index) => (
              <li key={`c-${index}`} data-testid={`refinement-correction-${index}`}>
                {(item as { kind?: string }).kind ?? "correction"}
                {(item as { timestamp?: string }).timestamp
                  ? ` · ${(item as { timestamp?: string }).timestamp}`
                  : ""}
              </li>
            ))}
          </ul>
        )}
      </details>

      <p data-testid="refinement-lifecycle" className="setup-tool-note">
        Lifecycle: {document?.lifecycle?.system ?? "doctor_lifecycle"}. Applied{" "}
        {document?.lifecycle?.applied ? "yes" : "no"}. Not production approval.
      </p>
    </section>
  );
}
