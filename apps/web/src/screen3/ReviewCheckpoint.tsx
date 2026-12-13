/** Top-center clinical review dock, revision-bound to the Screen 3 session head. */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { HistoryControls } from "./HistoryControls";
import { createClinicalReviewApi, type ClinicalReviewApi } from "./clinicalReviewApi";
import type {
  ClinicalReviewFinding,
  ClinicalReviewSnapshot,
  ClinicalReviewState,
} from "./clinicalReview";
import { mutationsAllowed, usePlanningState, type PlanningStore } from "./planningStore";
import type { ToothRef } from "./types";
import { ValidationIndicators } from "./ValidationIndicators";

const STATE_LABEL: Record<ClinicalReviewState, string> = {
  NOT_REVIEWED: "Review needed",
  REVIEW_REQUIRED: "Action required",
  REVIEW_IN_PROGRESS: "Review in progress",
  REVIEW_COMPLETED: "Review completed",
  REVIEW_OUTDATED: "Review outdated",
  BLOCKED: "Needs update",
};

function findingText(
  finding: ClinicalReviewFinding,
  verifiedLabels: ReadonlyMap<ToothRef, string>,
  localized = true,
): string {
  const label = (ref: string) => (localized ? verifiedLabels.get(ref as ToothRef) ?? "tooth identity unavailable" : "tooth identity unavailable");
  const measurement =
    typeof finding.measurement_mm === "number" ? ` · ${finding.measurement_mm.toFixed(2)} mm` : "";
  const stage = finding.stage_index === null
    ? "stage unavailable"
    : finding.stage_index === 0
      ? "accepted start"
      : `plan stage ${finding.stage_index + 1}`;
  return `${finding.kind[0].toUpperCase()}${finding.kind.slice(1)} · ${label(finding.tooth_a)} ↔ ${label(finding.tooth_b)} · ${stage}${measurement}`;
}

const FINDING_GROUPS: readonly ClinicalReviewFinding["kind"][] = ["collision", "contact", "proximity"];

function FindingGroups({
  findings,
  verifiedLabels,
  canLocalize,
  onNavigate,
  reviewed = false,
}: {
  findings: ClinicalReviewFinding[];
  verifiedLabels: ReadonlyMap<ToothRef, string>;
  canLocalize: (finding: ClinicalReviewFinding) => boolean;
  onNavigate: (finding: ClinicalReviewFinding) => void;
  reviewed?: boolean;
}): JSX.Element {
  return (
    <div className="s3-review-finding-groups">
      {FINDING_GROUPS.map((kind) => {
        const group = findings.filter((finding) => finding.kind === kind);
        if (!group.length) return null;
        return (
          <section key={kind} aria-label={`${kind} findings`} data-testid={`clinical-findings-${kind}`}>
            <h5>{kind === "proximity" ? "Proximity" : `${kind[0].toUpperCase()}${kind.slice(1)}s`}</h5>
            <ul className="s3-review-list">
              {group.map((finding) => {
                const localized = canLocalize(finding);
                return (
                  <li key={finding.finding_id} data-testid="clinical-review-finding" data-source="automated_validation" data-reviewed={reviewed ? "true" : "false"}>
                    <span>{findingText(finding, verifiedLabels, localized)}</span>
                    {finding.explanation ? <span className="s3-muted">{finding.explanation}</span> : null}
                    {localized ? (
                      <button type="button" className="text-button" onClick={() => onNavigate(finding)}>
                        Inspect tooth pair
                      </button>
                    ) : (
                      <span className="s3-muted" data-testid="clinical-review-localization-unavailable">
                        Localization unavailable: verified tooth identities or stage mapping are missing.
                      </span>
                    )}
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

export function ReviewCheckpoint({
  planning,
  pollMs,
  onBusyChange,
  onNavigateFinding,
  reviewApi: injectedReviewApi,
}: {
  planning: PlanningStore;
  pollMs?: number;
  onBusyChange?: (busy: boolean) => void;
  onNavigateFinding?: (toothA: ToothRef, toothB: ToothRef, stageIndex: number) => void;
  reviewApi?: ClinicalReviewApi;
}): JSX.Element {
  const caseId = planning.getState().caseId;
  const api = useMemo(
    () => injectedReviewApi ?? createClinicalReviewApi(caseId),
    [caseId, injectedReviewApi],
  );
  const session = usePlanningState(planning, (state) => state.session);
  const versionId = session?.head_version_id ?? null;
  const allowed = usePlanningState(planning, mutationsAllowed);
  const [open, setOpen] = useState(false);
  const [snapshot, setSnapshot] = useState<ClinicalReviewSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dockRef = useRef<HTMLDivElement | null>(null);
  const snapshotMatchesRevision = snapshot?.current_version_id === versionId;
  const state = snapshotMatchesRevision ? snapshot.state : "BLOCKED";
  const statusLabel = STATE_LABEL[state];

  const refresh = useCallback(async () => {
    try {
      const next = await api.get();
      setSnapshot(next);
      setError(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Review status could not be loaded.");
    }
  }, [api]);

  useEffect(() => {
    void refresh();
  }, [refresh, versionId]);
  useEffect(() => {
    if (!open) return;
    const timer = window.setInterval(() => void refresh(), pollMs ?? 1200);
    const closeOutside = (event: PointerEvent) => {
      if (dockRef.current && !dockRef.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOutside);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("pointerdown", closeOutside);
    };
  }, [open, pollMs, refresh]);

  const act = async (operation: () => Promise<ClinicalReviewSnapshot>) => {
    if (!versionId || busy) return;
    setBusy(true);
    setError(null);
    try {
      setSnapshot(await operation());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The review could not be saved.");
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const start = () => act(() => api.start(versionId!));
  const markFindings = () =>
    act(() =>
      api.markFindings(
        versionId!,
        (snapshot?.automated_findings ?? []).map((item) => item.finding_id),
      ),
    );
  const complete = () => act(() => api.complete(versionId!));

  const planTeeth = usePlanningState(planning, (value) => value.plan?.teeth ?? []);
  const stageCount = usePlanningState(planning, (value) => value.staging?.stage_count ?? null);
  const verifiedLabels = new Map<ToothRef, string>();
  for (const tooth of planTeeth) {
    if (tooth.accepted_fdi !== null && !tooth.requires_review) {
      verifiedLabels.set(tooth.tooth_ref, String(tooth.accepted_fdi));
    }
  }
  const localizable = (finding: ClinicalReviewFinding) => {
    return Number.isInteger(finding.stage_index) && finding.stage_index! >= 0 &&
      stageCount !== null && finding.stage_index! < stageCount &&
      verifiedLabels.has(finding.tooth_a as ToothRef) && verifiedLabels.has(finding.tooth_b as ToothRef);
  };
  const navigateFinding = (finding: ClinicalReviewFinding) => {
    if (!localizable(finding) || finding.stage_index === null) return;
    onNavigateFinding?.(finding.tooth_a as ToothRef, finding.tooth_b as ToothRef, finding.stage_index);
  };

  const currentCompleted =
    state === "REVIEW_COMPLETED" &&
    snapshot?.current_review?.version_id === versionId &&
    snapshot.current_review.acceptance !== null;
  return (
    <div ref={dockRef} className="s3-review-dock" data-testid="screen3-review" data-state={state}>
      <button
        type="button"
        className="text-button s3-review-status"
        data-testid="screen3-review-open"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        <span className={`s3-status-dot is-${stateTone(state)}`} aria-hidden="true" />
        Review
      </button>
      <div className="s3-review-panel" data-testid="screen3-review-panel" hidden={!open}>
        <header className="s3-review-heading">
          <div>
            <strong>Clinical Review</strong>
            <p className="s3-muted">Review for the current treatment revision</p>
          </div>
          <span className={`s3-review-state is-${stateTone(state)}`}>{statusLabel}</span>
        </header>
        <p className="s3-review-revision" data-testid="screen3-review-revision">
          Export requires a completed clinical review of this treatment revision.
        </p>

        {snapshot && !snapshotMatchesRevision ? (
          <p className="s3-callout" role="status" data-testid="screen3-review-stale-snapshot">
            Findings and review actions from another treatment revision are hidden while the current review loads.
          </p>
        ) : null}

        {snapshotMatchesRevision && snapshot?.blockers.length ? (
          <section className="s3-review-section" aria-label="Outstanding blockers">
            <h4>Outstanding blockers</h4>
            <ul className="s3-review-list" data-testid="screen3-review-blockers">
              {snapshot.blockers.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        ) : null}

        <section className="s3-review-section" aria-label="Automated findings">
          <h4>Automated findings</h4>
          <p className="s3-muted">
            Geometry checks for the current revision. These are engineering findings, not clinical
            conclusions. The category and measurement are shown as reported; no clinical severity is assigned.
          </p>
          {snapshotMatchesRevision && snapshot?.automated_findings.length ? (
            <div data-testid="screen3-review-automated" data-classification="automated">
              <FindingGroups findings={snapshot.automated_findings} verifiedLabels={verifiedLabels} canLocalize={localizable} onNavigate={navigateFinding} />
            </div>
          ) : (
            <p className="s3-muted" data-testid="screen3-review-no-findings">
              {snapshotMatchesRevision && snapshot?.validation_state === "COMPLETE"
                ? "No pair findings were reported for this revision."
                : "Current automated findings are unavailable until checks finish."}
            </p>
          )}
          <ValidationIndicators
            planning={planning}
            labels={verifiedLabels}
            pollMs={pollMs}
            showFindings={false}
            onBusyChange={onBusyChange}
          />
        </section>

        <section className="s3-review-section" aria-label="Doctor-reviewed findings">
          <h4>Doctor-reviewed findings</h4>
          {snapshotMatchesRevision && snapshot?.doctor_reviewed_findings.length ? (
            <div data-testid="screen3-review-doctor-findings" data-classification="doctor-reviewed">
              <FindingGroups findings={snapshot.doctor_reviewed_findings} verifiedLabels={verifiedLabels} canLocalize={localizable} onNavigate={navigateFinding} reviewed />
            </div>
          ) : (
            <p className="s3-muted" data-testid="screen3-review-no-doctor-findings">
              No automated findings have been marked as reviewed by the doctor.
            </p>
          )}
          {snapshotMatchesRevision && snapshot?.state === "REVIEW_IN_PROGRESS" ? (
            <button
              type="button"
              className="secondary-button"
              data-testid="screen3-review-mark-findings"
              disabled={!snapshot.can_mark_findings_reviewed || busy}
              onClick={() => void markFindings()}
            >
              Mark current findings reviewed
            </button>
          ) : null}
        </section>

        {currentCompleted ? (
          <section className="s3-review-acceptance" data-testid="screen3-review-acceptance">
            <strong>Doctor review explicitly accepted</strong>
            <span>
              Review recorded for the current treatment revision.
            </span>
            <span>{snapshot!.current_review!.acceptance!.accepted_at}</span>
            <p>
              This records review of findings only. It does not establish clinical validation or
              authorize treatment.
            </p>
          </section>
        ) : null}

        {snapshotMatchesRevision && snapshot?.can_start ? (
          <button
            type="button"
            className="secondary-button"
            data-testid="screen3-review-start"
            disabled={!allowed || busy}
            onClick={() => void start()}
          >
            Start review
          </button>
        ) : null}
        {snapshotMatchesRevision && snapshot?.state === "REVIEW_IN_PROGRESS" ? (
          <button
            type="button"
            className="primary-button"
            data-testid="screen3-review-complete"
            disabled={!snapshot.can_complete || busy}
            onClick={() => void complete()}
          >
            Complete and accept this review
          </button>
        ) : null}
        {error ? (
          <p className="s3-callout" role="alert" data-testid="screen3-review-error">
            {error}
          </p>
        ) : null}

        {snapshotMatchesRevision && snapshot?.history.length ? (
          <section className="s3-review-section" aria-label="Previous review history">
            <h4>Review history</h4>
            <ol className="s3-review-history" data-testid="screen3-review-history">
              {[...snapshot.history].reverse().map((entry) => (
                <li key={entry.review_id} data-version-id={entry.version_id}>
                  <strong>{entry.state === "COMPLETED" ? "Completed" : "In progress"}</strong>
                  <span>Review history for the current treatment revision</span>
                  <time>{entry.completed_at ?? entry.started_at}</time>
                </li>
              ))}
            </ol>
          </section>
        ) : null}
        <HistoryControls planning={planning} keyboard={false} undoRedo={false} />
      </div>
    </div>
  );
}

function stateTone(state: ClinicalReviewState): string {
  if (state === "REVIEW_COMPLETED") return "ok";
  if (state === "REVIEW_IN_PROGRESS") return "running";
  if (state === "REVIEW_OUTDATED" || state === "BLOCKED") return "error";
  return "idle";
}
