import { SEGMENT_WORKSPACE_STEPS, type SegmentWorkspaceStepId } from "./segmentWorkspaceSteps";

export type AutomatedJourneyRowState = "waiting" | "running" | "done" | "failed";

export interface AutomatedJourneyRow {
  id: string;
  label: string;
  state: AutomatedJourneyRowState;
}

export interface AutomatedCaseJourneyProps {
  activeStepId: SegmentWorkspaceStepId;
  completedSteps: readonly SegmentWorkspaceStepId[];
  detail: string;
  rows: readonly AutomatedJourneyRow[];
  failed?: boolean;
  failureDetail?: string | null;
  progress?: number | null;
  indeterminate?: boolean;
  onRetry?: () => void;
  retryLabel?: string;
}

export function AutomatedCaseJourney({
  activeStepId,
  completedSteps,
  detail,
  rows,
  failed = false,
  failureDetail = null,
  progress = null,
  indeterminate = false,
  onRetry,
  retryLabel = "Try again",
}: AutomatedCaseJourneyProps): JSX.Element {
  const activeIndex = SEGMENT_WORKSPACE_STEPS.findIndex((step) => step.id === activeStepId);
  const reviewing = activeStepId === "verify";

  return (
    <section
      className={`cad-automated-journey${failed ? " is-failed" : ""}${reviewing ? " is-review" : ""}`}
      data-testid="automated-case-journey"
      data-active-step={activeStepId}
      data-failed={failed ? "true" : "false"}
      aria-label="Automation Case Flow"
      aria-busy={!failed && !reviewing}
    >
      <header className="cad-automated-journey-header">
        <span className="cad-automated-journey-kicker">AUTOMATION CASE FLOW</span>
        <strong>
          {reviewing ? "Ready for review" : SEGMENT_WORKSPACE_STEPS[activeIndex]?.label}
        </strong>
        <p>{failed ? (failureDetail ?? detail) : detail}</p>
        <p className="cad-automated-journey-estimate" data-testid="automated-journey-estimate">
          <span>Estimated Time:</span>{" "}
          {failed
            ? "Recalculated when you retry"
            : reviewing
              ? "Processing complete"
              : "Varies by scan size and system load"}
        </p>
        {!failed && (progress !== null || indeterminate) ? (
          <div
            className={`cad-scan-prep-track${indeterminate ? " is-indeterminate" : ""}`}
            role="progressbar"
            aria-label={indeterminate ? "Automation progress" : "Scan preparation progress"}
            aria-valuemin={indeterminate ? undefined : 0}
            aria-valuemax={indeterminate ? undefined : 100}
            aria-valuenow={
              !indeterminate && progress !== null
                ? Math.round(Math.max(0, Math.min(1, progress)) * 100)
                : undefined
            }
          >
            <span
              className="cad-scan-prep-fill"
              style={
                !indeterminate && progress !== null
                  ? { width: `${Math.max(0, Math.min(1, progress)) * 100}%` }
                  : undefined
              }
            />
          </div>
        ) : null}
      </header>
      <ol className="cad-automated-journey-steps" aria-label="Case workflow stages">
        {SEGMENT_WORKSPACE_STEPS.map((step, index) => {
          const complete = completedSteps.includes(step.id);
          const current = step.id === activeStepId;
          const state = complete ? "done" : current ? (failed ? "failed" : "current") : "waiting";
          return (
            <li
              key={step.id}
              className={`is-${state}`}
              data-testid={`automated-journey-${step.id}`}
              data-state={state}
              aria-current={current ? "step" : undefined}
            >
              <span className="cad-automated-journey-marker" aria-hidden="true">
                {complete ? "✓" : index + 1}
              </span>
              <span>{step.label}</span>
            </li>
          );
        })}
      </ol>
      {rows.length > 0 ? (
        <ul className="cad-automated-journey-arches" aria-label="Arch processing status">
          {rows.map((row) => (
            <li
              key={row.id}
              data-testid={`automated-journey-arch-${row.id}`}
              data-state={row.state}
            >
              <span aria-hidden="true">
                {row.state === "done" ? "✓" : row.state === "failed" ? "!" : ""}
              </span>
              {row.label}
              <small>
                {row.state === "done"
                  ? "Ready"
                  : row.state === "failed"
                    ? "Needs attention"
                    : row.state === "running"
                      ? "In progress"
                      : "Waiting"}
              </small>
            </li>
          ))}
        </ul>
      ) : null}
      {reviewing ? (
        <p className="cad-automated-journey-review-note">
          Review the tooth identities and accept them when you are ready. Nothing is approved
          automatically.
        </p>
      ) : null}
      {failed && onRetry ? (
        <button
          type="button"
          className="cad-automated-journey-retry"
          onClick={onRetry}
          data-testid="automated-journey-retry"
        >
          {retryLabel}
        </button>
      ) : null}
    </section>
  );
}
