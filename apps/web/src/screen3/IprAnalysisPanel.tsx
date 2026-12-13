import { useEffect, useMemo, useState } from "react";
import type { IprAnalysisModel } from "./iprAnalysis";
import type { PlanningStore } from "./planningStore";
import type { DemoIprMark } from "./demo/demoOverlays";

export function IprAnalysisPanel({
  planning,
  model,
  stageIndex = 0,
  editable = false,
  validationBusy = false,
  onReviewPair,
  liveFindings = [],
}: {
  planning: PlanningStore;
  model: IprAnalysisModel;
  stageIndex?: number;
  editable?: boolean;
  validationBusy?: boolean;
  onReviewPair?: () => void;
  liveFindings?: readonly DemoIprMark[];
}): JSX.Element {
  const [visibleCount, setVisibleCount] = useState(40);
  const [checking, setChecking] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);
  const stageEvidence = useMemo(
    () => model.evidence.filter((item) => item.stageIndex === stageIndex),
    [model.evidence, stageIndex],
  );
  const stageContacts = useMemo(
    () => stageEvidence.filter((item) => item.kind === "contact"),
    [stageEvidence],
  );
  const stageCollisions = useMemo(
    () => stageEvidence.filter((item) => item.kind === "collision"),
    [stageEvidence],
  );
  const visibleEvidence = stageEvidence.slice(0, visibleCount);
  useEffect(() => setVisibleCount(40), [model.revisionId, model.stagingId, stageIndex]);
  const runCheck = async () => {
    if (!editable || checking) return;
    setChecking(true);
    setCheckError(null);
    try {
      await planning.submitValidation({ retryFailed: true });
    } catch (error) {
      setCheckError(error instanceof Error ? error.message : "The geometry check could not be started.");
    } finally {
      setChecking(false);
    }
  };
  const localizeAndNavigate = (item: IprAnalysisModel["evidence"][number]) => {
    if (!item.navigable) return;
    planning.setStageIndex(item.stageIndex);
    planning.select([item.toothA, item.toothB]);
    onReviewPair?.();
  };
  return (
    <section className="s3-ipr-analysis" aria-label="IPR analysis" data-testid="screen3-ipr-analysis" data-state={model.state} data-version-id={model.revisionId ?? ""} data-staging-id={model.stagingId ?? ""}>
      <header>
        <strong>IPR Analysis · contacts, proximity &amp; collisions</strong>
        <span>{model.state === "current" ? "Current validator evidence" : model.state === "outdated" ? "Outdated" : "Unavailable"}</span>
      </header>
      <p className="s3-muted">
        Amber marks show contacts, blue marks show proximity, and red marks show collisions on the scan. These are geometric review locations, not an enamel-reduction amount or prescription.
      </p>
      <dl className="s3-ipr-states">
        <div><dt>Current-stage contacts</dt><dd data-testid="screen3-ipr-scan-count">{model.state === "current" ? `${stageContacts.length}` : "Waiting for a current geometry check"}</dd></div>
        <div><dt>Current-stage collisions</dt><dd data-testid="screen3-collision-count">{model.state === "current" ? `${stageCollisions.length}` : "Waiting for a current geometry check"}</dd></div>
        <div><dt>IPR amount</dt><dd>Not calculated — contact geometry does not establish enamel reduction.</dd></div>
        <div><dt>Proposal review</dt><dd>Unavailable — no revision-bound IPR proposal exists.</dd></div>
        <div><dt>Doctor approval</dt><dd>Not approved — approval is unavailable without a proposal.</dd></div>
      </dl>
      {liveFindings.length > 0 ? (
        <section className="s3-ipr-live-preview" aria-label="Live interproximal preview">
          <strong>Live setup preview · {liveFindings.length} current pair findings</strong>
          <p>These values refresh as teeth move. They describe current surface geometry; they are not prescribed enamel reduction.</p>
          <ul>
            {liveFindings.map((item) => (
              <li key={item.id} data-kind={item.kind ?? "contact"}>
                <span>{item.label}</span>
                <strong>
                  {item.kind === "collision" ? "Collision" : item.kind === "proximity" ? "Clearance" : "Contact"}
                  {item.measurementMm == null ? "" : ` · ${item.measurementMm.toFixed(2)} mm`}
                </strong>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {model.state !== "current" ? (
        <p className="s3-callout" role="status">
          {model.state === "outdated"
            ? "The previous geometric check does not match the current Treatment Plan revision. Run the current check before reviewing contact evidence."
            : "Current contact evidence is unavailable until geometric checks finish for this revision."}
        </p>
      ) : null}
      {model.state !== "current" ? (
        <button
          type="button"
          className="secondary-button"
          data-testid="screen3-ipr-run-check"
          disabled={!editable || checking || validationBusy}
          onClick={() => void runCheck()}
        >
          {checking || validationBusy ? "Checking geometry…" : "Check current setup"}
        </button>
      ) : null}
      {checkError ? <p role="alert" className="s3-callout">{checkError}</p> : null}
      {model.state === "current" && stageEvidence.length ? (
        <ul className="s3-ipr-evidence" data-testid="screen3-ipr-evidence">
          {visibleEvidence.map((item) => (
            <li key={item.key} data-kind={item.kind} data-source={item.source} data-stage-id={item.stageId}>
              <div>
                <strong>
                  {item.kind === "collision"
                    ? "Detected collision"
                    : item.kind === "contact"
                      ? "Detected contact"
                      : "Proximity"}
                </strong>
                <span>
                  {item.navigable
                    ? `FDI ${item.toothALabel} ↔ FDI ${item.toothBLabel}`
                    : "Affected tooth identities are not verified; pair localization unavailable."}
                  {item.measuredValueMm === null
                    ? " · no measurement provided"
                    : ` · measured ${item.kind === "collision" ? "penetration depth" : "separation"} ${item.measuredValueMm.toFixed(3)} mm`}
                  {` · ${item.stageIndex === 0 ? "accepted start" : `plan stage ${item.stageIndex + 1}`}`}
                  {item.stageIndex === stageIndex ? " · marked on scan" : ""}
                </span>
              </div>
              {item.navigable ? (
                <>
                  <button type="button" className="text-button" onClick={() => localizeAndNavigate(item)}>
                    Review pair in Movement
                  </button>
                  <details>
                    <summary>Source geometry bindings</summary>
                    <code>{item.sourceGeometryBindingA}</code>
                    <code>{item.sourceGeometryBindingB}</code>
                  </details>
                </>
              ) : (
                <span className="s3-muted">Navigation unavailable</span>
              )}
              <small>Validator evidence only; no clinical IPR amount or contact-surface prescription is provided.</small>
            </li>
          ))}
          {visibleCount < stageEvidence.length ? (
            <li className="s3-ipr-more">
              <button
                type="button"
                className="text-button"
                data-testid="screen3-ipr-load-more"
                onClick={() => setVisibleCount((count) => count + 40)}
              >
                Show more current-stage findings ({stageEvidence.length - visibleCount} remaining)
              </button>
            </li>
          ) : null}
        </ul>
      ) : model.state === "current" && model.evidence.length ? (
        <p className="s3-muted" data-testid="screen3-ipr-stale-evidence-hidden">
          No contact or proximity findings were reported for the current stage. Findings on other stages remain available when you move the timeline.
        </p>
      ) : (
        <p className="s3-muted" data-testid="screen3-ipr-no-evidence">
          {model.state === "current"
            ? "No contact or proximity findings were reported for the current setup. This does not determine whether IPR is clinically indicated."
            : "No current contact findings are available yet."}
        </p>
      )}
      <p className="s3-ipr-safety-note">
        Findings can be reviewed in Movement, but are never corrected automatically. No enamel or tooth geometry is modified; any adjustment requires doctor review and an explicit edit.
      </p>
    </section>
  );
}
