/**
 * Screen 2 operation loader: one compact dark card with a gold track over the live viewport.
 * Shared by automatic scan preparation and automatic segmentation so both read as one system.
 * It never covers the model with an opaque layer and never replaces the scan.
 */

export type CadOperationRowState = "waiting" | "running" | "done" | "failed";

export interface CadOperationLoaderRow {
  id: string;
  state: CadOperationRowState;
  text: string;
  /** Caller-specific state echoed into `data-arch-state` (kept stable for existing callers). */
  dataState?: string;
  currentStepId?: string | null;
}

export interface CadOperationLoaderView {
  visible: boolean;
  title: string;
  headline: string | null;
  statusLine: string | null;
  /** 0–1 from real checkpoints; null when only the state is known. */
  progress: number | null;
  /** Running with no measurable progress: show a calm indeterminate track, never a number. */
  indeterminate: boolean;
  complete: boolean;
  failed: boolean;
  rows: readonly CadOperationLoaderRow[];
  detail: string | null;
  technicalDetail: string | null;
  canRetry: boolean;
  /** Echoed as `data-<prefix>-stage`. */
  stage: string;
}

export interface CadOperationLoaderProps {
  view: CadOperationLoaderView;
  /** `scan-prep` or `seg-run`: prefixes test ids and the stage data attribute. */
  testIdPrefix: string;
  onRetry?: () => void;
}

/** A running step with no measurable progress. Same card as scan preparation and segmentation. */
export function indeterminateLoader(title: string, headline: string | null = null, statusLine: string | null = null): CadOperationLoaderView {
  return {
    visible: true,
    title,
    headline,
    statusLine,
    progress: null,
    indeterminate: true,
    complete: false,
    failed: false,
    rows: [],
    detail: null,
    technicalDetail: null,
    canRetry: false,
    stage: "running",
  };
}

export function CadOperationLoader({ view, testIdPrefix, onRetry }: CadOperationLoaderProps): JSX.Element | null {
  if (!view.visible) return null;
  const tone = view.failed ? "is-failed" : view.complete ? "is-complete" : "is-running";
  const percent = view.progress == null ? null : Math.round(view.progress * 100);
  const indeterminate = !view.failed && !view.complete && percent == null && view.indeterminate;
  const stageAttr = { [`data-${testIdPrefix}-stage`]: view.stage };
  return (
    <div
      className={`cad-scan-prep ${tone}`}
      data-testid={`${testIdPrefix}-overlay`}
      {...stageAttr}
      role="status"
      aria-live="polite"
    >
      <div className="cad-scan-prep-head">
        <div className="cad-scan-prep-titles">
          <strong className="cad-scan-prep-title" data-testid={`${testIdPrefix}-title`}>
            {view.title}
          </strong>
          {view.headline ? (
            <span className="cad-scan-prep-headline" data-testid={`${testIdPrefix}-headline`}>
              {view.headline}
              {view.complete ? (
                <span className="cad-scan-prep-check" aria-hidden="true">
                  {" "}✓
                </span>
              ) : null}
            </span>
          ) : null}
        </div>
      </div>
      {view.statusLine ? (
        <span className="cad-scan-prep-status" data-testid={`${testIdPrefix}-status`}>
          {view.statusLine}
        </span>
      ) : null}
      {view.failed ? null : (
        <div
          className={`cad-scan-prep-track${indeterminate ? " is-indeterminate" : ""}`}
          role={percent == null ? undefined : "progressbar"}
          aria-valuemin={percent == null ? undefined : 0}
          aria-valuemax={percent == null ? undefined : 100}
          aria-valuenow={percent ?? undefined}
          aria-busy={indeterminate || undefined}
          data-testid={`${testIdPrefix}-track`}
          data-indeterminate={indeterminate ? "true" : "false"}
        >
          <div
            className="cad-scan-prep-fill"
            style={indeterminate ? undefined : { width: `${view.complete ? 100 : percent ?? 0}%` }}
          />
        </div>
      )}
      {view.rows.length > 0 ? (
        <ul className="cad-scan-prep-arches">
          {view.rows.map((row) => (
            <li
              key={row.id}
              className={`cad-scan-prep-arch is-${row.dataState ?? row.state}`}
              data-testid={`${testIdPrefix}-arch-${row.id}`}
              data-arch-state={row.dataState ?? row.state}
              data-current-step={row.currentStepId ?? undefined}
            >
              <span className="cad-scan-prep-arch-row">
                <span className="cad-scan-prep-mark" aria-hidden="true">
                  {row.state === "done" ? "✓" : row.state === "failed" ? "!" : ""}
                </span>
                <span>{row.text}</span>
              </span>
            </li>
          ))}
        </ul>
      ) : null}
      {view.detail ? <span className="cad-scan-prep-detail">{view.detail}</span> : null}
      {view.technicalDetail ? (
        <code className="cad-scan-prep-technical" data-testid={`${testIdPrefix}-technical`}>
          {view.technicalDetail}
        </code>
      ) : null}
      {view.canRetry && onRetry ? (
        <button
          type="button"
          className="cad-scan-prep-retry"
          data-testid={`${testIdPrefix}-retry`}
          onClick={onRetry}
        >
          Try again
        </button>
      ) : null}
    </div>
  );
}
