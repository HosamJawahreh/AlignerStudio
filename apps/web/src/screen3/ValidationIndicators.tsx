/**
 * Contact and collision check for the head version (blueprint §7.9, §9.9).
 *
 * - Shows the background job state of the head staging: not checked, checking, up to
 *   date, out of date or failed. Polling runs only while the head job is pending or
 *   running and never blocks editing.
 * - Findings are shown only when the result is current for the head (see
 *   `validationStatus.ts`); a stale or mismatched result is announced, never shown.
 * - Stage 0 findings come from the accepted geometry before any movement and are kept
 *   apart from findings the plan creates at later stages.
 * - Thresholds and statuses are the existing validator's engineering values; there is no
 *   clinical limit and no approval here. Identities stay in data attributes only.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { toothNumber } from "./clinicalText";
import { mutationsAllowed, usePlanningState, type PlanningStore } from "./planningStore";
import type { ToothRef } from "./types";
import {
  validationView,
  type FindingView,
  type StageFindingsView,
  type ValidationView,
} from "./validationStatus";

export interface ValidationIndicatorsProps {
  planning: PlanningStore;
  /** FDI labels by tooth ref; the ref is never shown. */
  labels?: ReadonlyMap<ToothRef, string>;
  /** Poll interval while the head job is pending or running (UI setting). */
  pollMs?: number;
  /** When false, the collision and contact list stays hidden. The check itself still runs. */
  showFindings?: boolean;
  /** True while Check is submitting, running, or loading its result. */
  onBusyChange?: (busy: boolean) => void;
  schedule?: (callback: () => void, ms: number) => unknown;
  cancel?: (handle: unknown) => void;
  className?: string;
}

const defaultSchedule = (callback: () => void, ms: number): unknown => setTimeout(callback, ms);
const defaultCancel = (handle: unknown): void =>
  clearTimeout(handle as ReturnType<typeof setTimeout>);

function mm(value: number | null): string {
  return value === null ? "—" : `${Number(value.toFixed(2))} mm`;
}

const KIND_LABEL: Record<FindingView["kind"], string> = {
  collision: "Collision",
  contact: "Contact",
  proximity: "Close",
};

export const VALIDATION_STATUS: Record<ValidationView["state"], { label: string; tone: string }> = {
  none: { label: "Not checked", tone: "idle" },
  pending: { label: "Checking…", tone: "running" },
  running: { label: "Checking…", tone: "running" },
  loading: { label: "Loading result…", tone: "running" },
  current: { label: "Up to date", tone: "ok" },
  stale: { label: "Out of date", tone: "stale" },
  mismatch: { label: "Out of date", tone: "stale" },
  error: { label: "Check failed", tone: "error" },
};

const STALE_TEXT: Record<string, string> = {
  staging_changed: "The plan changed since the last check.",
  source_changed: "The accepted teeth changed in Verify Teeth.",
};

function Finding({
  item,
  stage,
  label,
  onSelect,
}: {
  item: FindingView;
  stage: StageFindingsView;
  label: (ref: ToothRef) => string;
  onSelect: (item: FindingView, stage: StageFindingsView) => void;
}) {
  const origin =
    item.origin === "source"
      ? "in accepted teeth"
      : item.origin === "new"
        ? "new in plan"
        : `also at start (${mm(item.stage0Value)})`;
  return (
    <li
      className={`s3-finding is-${item.kind}`}
      data-testid="validation-finding"
      data-kind={item.kind}
      data-origin={item.origin}
      data-tooth-a={item.toothA}
      data-tooth-b={item.toothB}
      data-value-mm={item.value ?? ""}
    >
      <button
        type="button"
        className="s3-finding-pair"
        data-testid="validation-finding-select"
        onClick={() => onSelect(item, stage)}
        title="Show this pair at this stage"
      >
        {label(item.toothA)} ↔ {label(item.toothB)}
      </button>
      <span className="s3-finding-kind">
        {KIND_LABEL[item.kind]} {mm(item.value)}
      </span>
      <span className="s3-finding-origin">{origin}</span>
    </li>
  );
}

function Counts({ stage }: { stage: StageFindingsView }) {
  const count = (kind: FindingView["kind"]) =>
    stage.findings.filter((item) => item.kind === kind).length;
  return (
    <span className="s3-counts" data-testid="validation-counts" data-status={stage.status ?? ""}>
      {count("collision")} collisions · {count("contact")} contacts
      {count("proximity") > 0 ? ` · ${count("proximity")} close` : ""}
    </span>
  );
}

function CurrentResult({
  view,
  label,
  onSelect,
}: {
  view: ValidationView;
  label: (ref: ToothRef) => string;
  onSelect: (item: FindingView, stage: StageFindingsView) => void;
}) {
  const [source, ...moved] = view.stages;
  const withFindings = moved.filter((stage) => stage.findings.length > 0);
  return (
    <>
      {source ? (
        <section
          className="s3-findings-group"
          data-testid="validation-source"
          data-stage-id={source.stageId}
        >
          <header>
            <span className="s3-section-label">Accepted start</span>
            <Counts stage={source} />
          </header>
          <p className="s3-muted">Present before any movement.</p>
          <ul>
            {source.findings.map((item) => (
              <Finding
                key={`${item.kind}|${item.toothA}|${item.toothB}`}
                item={item}
                stage={source}
                label={label}
                onSelect={onSelect}
              />
            ))}
          </ul>
        </section>
      ) : null}

      <section className="s3-findings-group" data-testid="validation-movement">
        <header>
          <span className="s3-section-label">Plan stages</span>
        </header>
        {moved.length === 0 ? (
          <p className="s3-muted" data-testid="validation-no-movement">
            No movement yet.
          </p>
        ) : withFindings.length === 0 ? (
          <p className="s3-muted" data-testid="validation-movement-clear">
            No contacts or collisions in plan stages.
          </p>
        ) : (
          withFindings.map((stage) => {
            const fresh = stage.findings.filter((item) => item.origin === "new");
            const inherited = stage.findings.filter((item) => item.origin !== "new");
            return (
              <div
                key={stage.stageId}
                className="s3-stage-findings"
                data-testid="validation-stage-findings"
                data-stage-id={stage.stageId}
                data-stage-index={stage.index}
                data-new-findings={fresh.length}
                data-stage0-findings={inherited.length}
              >
                <header>
                  <span>Stage {stage.index}</span>
                  <span className="s3-muted">
                    {fresh.length} new · {inherited.length} from start
                  </span>
                </header>
                <ul>
                  {[...fresh, ...inherited].map((item) => (
                    <Finding
                      key={`${item.kind}|${item.toothA}|${item.toothB}`}
                      item={item}
                      stage={stage}
                      label={label}
                      onSelect={onSelect}
                    />
                  ))}
                </ul>
                {stage.errors.length > 0 ? (
                  <p className="s3-muted" data-testid="validation-stage-errors">
                    Some pairs could not be checked at this stage.
                  </p>
                ) : null}
              </div>
            );
          })
        )}
      </section>
    </>
  );
}

export function ValidationIndicators({
  planning,
  labels,
  pollMs = 1000,
  showFindings = true,
  onBusyChange,
  schedule = defaultSchedule,
  cancel = defaultCancel,
  className,
}: ValidationIndicatorsProps) {
  const session = usePlanningState(planning, (state) => state.session);
  const staging = usePlanningState(planning, (state) => state.staging);
  const validation = usePlanningState(planning, (state) => state.validation);
  const allowed = usePlanningState(planning, mutationsAllowed);
  const view = useMemo(
    () => validationView({ session, staging, validation }),
    [session, staging, validation],
  );
  const [tick, setTick] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const loaded = useRef<string | null>(null);

  const polling = view.state === "pending" || view.state === "running";
  const busy = submitting || polling || view.state === "loading";
  useEffect(() => {
    onBusyChange?.(busy);
  }, [busy, onBusyChange]);
  useEffect(() => {
    if (!polling) return;
    let live = true;
    const handle = schedule(() => {
      void planning.refreshValidation().finally(() => {
        if (live) setTick((value) => value + 1);
      });
    }, pollMs);
    return () => {
      live = false;
      cancel(handle);
    };
  }, [polling, tick, validation, planning, pollMs, schedule, cancel]);

  useEffect(() => {
    if (view.state !== "loading" || !view.stagingId || loaded.current === view.stagingId) return;
    loaded.current = view.stagingId;
    void planning.refreshValidation();
  }, [view.state, view.stagingId, planning]);

  const submit = async (retryFailed: boolean) => {
    setSubmitting(true);
    try {
      await planning.submitValidation({ retryFailed });
    } finally {
      setSubmitting(false);
    }
  };

  const onSelect = (item: FindingView, stage: StageFindingsView) => {
    planning.setStageIndex(stage.index);
    planning.select([item.toothA, item.toothB]);
  };
  const label = (ref: ToothRef) => labels?.get(ref) ?? toothNumber(null, ref);

  const canRun = allowed && !submitting && staging !== null;
  const reason = view.reason ?? "";
  const status = VALIDATION_STATUS[view.state];
  return (
    <section
      className={`s3-validation ${className ?? ""}`.trim()}
      aria-label="Contacts and collisions"
      data-testid="validation-indicators"
      data-state={view.state}
      data-reason={reason}
    >
      <div className="s3-status-row">
        <span className={`s3-status-dot is-${status.tone}`} aria-hidden="true" />
        <span
          className="s3-status-text"
          data-testid="validation-association"
          data-version-id={view.versionId ?? ""}
          data-staging-id={view.stagingId ?? ""}
        >
          {status.label}
        </span>
        {view.state === "none" || view.state === "stale" || view.state === "mismatch" ? (
          <button
            type="button"
            className="secondary-button"
            data-testid="validation-run"
            disabled={!canRun}
            onClick={() => void submit(false)}
          >
            Check
          </button>
        ) : null}
        {view.state === "error" ? (
          <button
            type="button"
            className="secondary-button"
            data-testid="validation-retry"
            disabled={!canRun}
            onClick={() => void submit(true)}
          >
            Retry
          </button>
        ) : null}
      </div>

      {view.state === "none" ? (
        <p className="s3-muted" data-testid="validation-none">
          Check contacts and collisions for every stage.
        </p>
      ) : null}
      {polling ? (
        <p className="s3-muted" role="status" data-testid="validation-pending">
          Editing stays available.
        </p>
      ) : null}
      {view.state === "loading" ? (
        <p className="s3-muted" role="status" data-testid="validation-loading">
          Loading the result…
        </p>
      ) : null}
      {view.state === "stale" ? (
        <p className="s3-muted" role="status" data-testid="validation-stale" data-code={reason}>
          {STALE_TEXT[reason] ?? STALE_TEXT.staging_changed}
        </p>
      ) : null}
      {view.state === "mismatch" ? (
        <p className="s3-muted" role="status" data-testid="validation-mismatch" data-code={reason}>
          The last result does not match this plan and is not shown.
        </p>
      ) : null}
      {view.state === "error" ? (
        <p
          className="s3-callout"
          role="alert"
          data-testid="validation-error"
          data-code={reason}
          data-message={view.error?.message ?? ""}
        >
          The check could not run. Retry, or keep planning.
        </p>
      ) : null}

      {showFindings && view.state === "current" ? (
        <CurrentResult view={view} label={label} onSelect={onSelect} />
      ) : null}

      {showFindings ? (
      <p className="s3-review-note" data-testid="validation-label">
        Geometric check with engineering thresholds · clinical thresholds pending review
        {view.thresholds ? (
          <span data-testid="validation-thresholds">
            {" "}
            (contact {view.thresholds.contact} mm, collision {view.thresholds.collision} mm,
            proximity {view.thresholds.proximity} mm)
          </span>
        ) : null}
      </p>
      ) : null}
      {view.state === "current" && view.runtimeMs !== null ? (
        <span
          hidden
          data-testid="validation-runtime"
          data-runtime-ms={view.runtimeMs}
          data-slow={view.slow ? "true" : "false"}
        />
      ) : null}
    </section>
  );
}
