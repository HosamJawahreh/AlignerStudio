import type { DemoIprMark } from "./demo/demoOverlays";
import type { ToothRef } from "./types";

export interface FindingReviewOverlayProps {
  findings: readonly DemoIprMark[];
  labelFor: (toothRef: ToothRef) => string;
  reviewingFinding: DemoIprMark | null;
  movementStepMm: number;
  movementBusy: boolean;
  movementNotice: { kind: "success" | "error" | "pending"; text: string } | null;
  canNudgeTooth: (toothRef: ToothRef) => boolean;
  onReviewTooth: (finding: DemoIprMark, toothRef: ToothRef) => void;
  onNudgeTooth: (toothRef: ToothRef, direction: 1 | -1) => void;
  onClearReview: () => void;
}

function kindLabel(kind: DemoIprMark["kind"]): string {
  if (kind === "collision") return "Collision";
  if (kind === "proximity") return "Proximity";
  return "Contact";
}

export function FindingReviewOverlay({
  findings,
  labelFor,
  reviewingFinding,
  movementStepMm,
  movementBusy,
  movementNotice,
  canNudgeTooth,
  onReviewTooth,
  onNudgeTooth,
  onClearReview,
}: FindingReviewOverlayProps) {
  if (findings.length === 0) return null;

  return (
    <details
      className="s3-finding-review"
      aria-label="Current scan findings"
      data-testid="screen3-finding-review"
    >
      <summary>
        <div>
          <strong>Current scan findings</strong>
          <span>{findings.length} measurements</span>
        </div>
      </summary>
      {reviewingFinding ? (
        <div className="s3-finding-review-pinned" role="status">
          <span>
            Keeping {reviewingFinding.label} visible while the target-stage movement editor is open.
          </span>
          <button type="button" className="text-button" onClick={onClearReview}>
            Clear
          </button>
        </div>
      ) : null}
      <ul>
        {findings.map((finding) => {
          const measurement =
            finding.measurementMm != null && Number.isFinite(finding.measurementMm)
              ? `Measured ${finding.measurementMm.toFixed(2)} mm`
              : "Measurement unavailable";
          return (
            <li
              key={`${finding.id}:${finding.stageIndex ?? "live"}`}
              data-kind={finding.kind ?? "contact"}
              data-reviewing={
                reviewingFinding?.id === finding.id &&
                reviewingFinding.stageIndex === finding.stageIndex
                  ? "true"
                  : "false"
              }
            >
              <div className="s3-finding-review-copy">
                <strong>{kindLabel(finding.kind)}</strong>
                <span>{finding.label}</span>
                <small>{measurement}</small>
              </div>
              <div className="s3-finding-review-actions">
                {[finding.a, finding.b].map((toothRef) => {
                  const label = labelFor(toothRef);
                  const movementAllowed = canNudgeTooth(toothRef);
                  return (
                    <div className="s3-finding-tooth-actions" key={toothRef}>
                      <button
                        type="button"
                        className="secondary-button"
                        aria-label={`Review ${label} movement`}
                        onClick={() => onReviewTooth(finding, toothRef)}
                      >
                        {label}
                      </button>
                      <button
                        type="button"
                        className="s3-finding-nudge"
                        aria-label={`Intrude ${label} by ${movementStepMm.toFixed(2)} mm`}
                        title={
                          movementAllowed
                            ? `Intrude by ${movementStepMm.toFixed(2)} mm`
                            : "Movement is unavailable for this tooth or plan"
                        }
                        disabled={movementBusy || !movementAllowed}
                        onClick={() => onNudgeTooth(toothRef, -1)}
                      >
                        ↓
                      </button>
                      <button
                        type="button"
                        className="s3-finding-nudge"
                        aria-label={`Extrude ${label} by ${movementStepMm.toFixed(2)} mm`}
                        title={
                          movementAllowed
                            ? `Extrude by ${movementStepMm.toFixed(2)} mm`
                            : "Movement is unavailable for this tooth or plan"
                        }
                        disabled={movementBusy || !movementAllowed}
                        onClick={() => onNudgeTooth(toothRef, 1)}
                      >
                        ↑
                      </button>
                    </div>
                  );
                })}
              </div>
            </li>
          );
        })}
      </ul>
      {movementNotice ? (
        <p
          className={`s3-finding-movement-notice is-${movementNotice.kind}`}
          role={movementNotice.kind === "error" ? "alert" : "status"}
          aria-live="polite"
        >
          {movementNotice.text}
        </p>
      ) : null}
      <p>
        Measurements are geometric evidence, not an IPR prescription. Each arrow saves one intrusion
        or extrusion step for its labeled tooth.
      </p>
    </details>
  );
}
