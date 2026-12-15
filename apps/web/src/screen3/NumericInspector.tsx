/**
 * Screen 3 Movement inspector (blueprint §9.5) for the single selected tooth.
 *
 * - Values are the server's derived DOFs of the head version (`tooth.dofs`); the client
 *   computes none. Typed fields are an input draft only, never stored as authority.
 * - Typed entry sends `POST /edits/numeric` with all six DOFs: touched fields from the
 *   draft, untouched fields with the server's exact values.
 * - ± steps send `POST /edits/increment` (`source: "nudge"`) along one axis of the
 *   CURRENT tooth frame.
 * - Every mutation goes through the planning store (head `base_version_id`, 409 handling,
 *   snapshot refresh); after a commit the fields show the new server-derived view.
 * - Locked, excluded and review-locked teeth are read-only; server codes stay in
 *   `data-code`, the doctor reads clinical wording.
 * - With several teeth selected it shows the batch panel (`BatchInspector.tsx`).
 */

import { useEffect, useState } from "react";
import { BatchInspector } from "./BatchInspector";
import {
  clinicalMessage,
  DOF_ORDER,
  DOF_PRESENTATION,
  dofReviewPending,
  formatDof,
  toothName,
  toothNumber,
} from "./clinicalText";
import { ReviewPendingNote, toothStatusChip } from "./inspectorParts";
import { CrownTopologyStatus } from "./CrownTopologyStatus";
import type { CrownGeometry } from "./geometryCache";
import { DOF_FIELDS, NUDGE_STEPS, dofIncrement, isLinearDof, type DofField } from "./movement";
import {
  mutationsAllowed,
  poseRefusal,
  usePlanningState,
  type MutationOutcome,
  type PlanningStore,
} from "./planningStore";
import type { ClinicalDofsInput, ToothView } from "./types";

export interface NumericInspectorProps {
  planning: PlanningStore;
  crown?: CrownGeometry | null;
  displayLabel?: string;
  className?: string;
  movementStepMm?: number;
  onMovementStepMmChange?: (step: number) => void;
}

type Draft = Partial<Record<DofField, string>>;

interface Notice {
  kind: "ok" | "error";
  code: string;
  text: string;
}

function noticeFor(outcome: MutationOutcome, demo: boolean): Notice {
  switch (outcome.status) {
    case "committed":
      return {
        kind: "ok",
        code: outcome.idempotent ? "idempotent" : "committed",
        text: demo
          ? "Preview only. Not saved as a treatment plan."
          : outcome.idempotent
            ? "Already applied."
            : "Saved.",
      };
    case "conflict":
      return { kind: "error", code: "version_conflict", text: clinicalMessage("version_conflict") };
    case "rejected":
      return { kind: "error", code: outcome.error.code, text: clinicalMessage(outcome.error.code) };
    case "refused":
      return { kind: "error", code: outcome.reason, text: clinicalMessage(outcome.reason) };
    default:
      return { kind: "ok", code: outcome.status, text: "" };
  }
}

export function NumericInspector({
  planning,
  crown = null,
  displayLabel,
  className,
  movementStepMm,
  onMovementStepMmChange,
}: NumericInspectorProps) {
  const phase = usePlanningState(planning, (state) => state.phase);
  const plan = usePlanningState(planning, (state) => state.plan);
  const frames = usePlanningState(planning, (state) => state.frames);
  const selection = usePlanningState(planning, (state) => state.selection);
  const mutating = usePlanningState(planning, (state) => state.mutating);
  const allowed = usePlanningState(planning, mutationsAllowed);
  const toothRef = selection.length === 1 ? selection[0] : null;
  const refusal = usePlanningState(planning, (state) =>
    toothRef ? poseRefusal(state, toothRef) : null,
  );
  const [draft, setDraft] = useState<Draft>({});
  const [notice, setNotice] = useState<Notice | null>(null);
  const [localMmStep, setLocalMmStep] = useState<number>(NUDGE_STEPS.mm[1]);
  const [degStep, setDegStep] = useState<number>(NUDGE_STEPS.deg[1]);
  const mmStep = movementStepMm ?? localMmStep;
  const setMmStep = onMovementStepMmChange ?? setLocalMmStep;

  useEffect(() => {
    setDraft({});
    setNotice(null);
  }, [toothRef]);

  const shell = (body: JSX.Element, state: string) => (
    <section
      className={`s3-inspector ${className ?? ""}`.trim()}
      aria-label="Movement inspector"
      data-testid="numeric-inspector"
      data-state={state}
      data-version-id={plan?.version_id ?? ""}
    >
      {body}
    </section>
  );

  if (phase !== "ready" || !plan) return shell(<p className="s3-empty">Loading…</p>, "no_plan");
  if (selection.length === 0) {
    return shell(
      <div className="s3-empty" data-testid="inspector-empty">
        <p className="s3-empty-title">No tooth selected</p>
        <p>Click a tooth in the 3D view or the chart. Shift-click adds teeth.</p>
      </div>,
      "no_selection",
    );
  }
  if (!toothRef) {
    return shell(<BatchInspector planning={planning} toothRefs={selection} />, "multi_selection");
  }
  const tooth: ToothView | undefined = plan.teeth.find((item) => item.tooth_ref === toothRef);
  if (!tooth) return shell(<p className="s3-empty">This tooth is not in the plan.</p>, "unknown");
  const frame = frames?.tooth_frames[toothRef] ?? null;
  const blocked = refusal ?? (allowed ? null : "mutations_not_allowed");
  const busy = mutating !== null;
  const dofs = tooth.dofs;
  const typedEnabled = !blocked && !busy && dofs !== null;
  const nudgeEnabled = !blocked && !busy && frame !== null;
  const touched = DOF_FIELDS.filter((field) => draft[field] !== undefined);
  const chip = toothStatusChip(tooth);
  const config = plan.convention_config;

  const run = async (action: Promise<MutationOutcome>) => {
    const outcome = await action;
    setNotice(noticeFor(outcome, plan.acceptance_kind === "demo_not_accepted"));
    if (outcome.status === "committed") setDraft({});
  };

  const apply = () => {
    if (!typedEnabled || !dofs || touched.length === 0) return;
    const values = {} as ClinicalDofsInput;
    for (const field of DOF_FIELDS) {
      const text = draft[field];
      const value = text === undefined ? dofs[field] : Number(text.trim());
      if (text !== undefined && (text.trim() === "" || !Number.isFinite(value))) {
        setNotice({
          kind: "error",
          code: "dofs_invalid",
          text: `${DOF_PRESENTATION[field].label}: enter a number.`,
        });
        return;
      }
      values[field] = value;
    }
    void run(planning.numericEdit(toothRef, values));
  };

  const nudge = (field: DofField, direction: 1 | -1) => {
    if (!nudgeEnabled || !frame) return;
    const amount = direction * (isLinearDof(field) ? mmStep : degStep);
    const increment = dofIncrement(field, amount, {
      mesialSign: frame.mesial_sign,
      rotationSign: config.rotation_sign,
    });
    void run(
      planning.incrementEdit(toothRef, increment.rotation_wxyz, increment.translation_mm, "nudge"),
    );
  };

  const name = toothName(tooth.accepted_fdi);
  return shell(
    <>
      <header className="s3-tooth-head" data-testid="inspector-tooth" data-tooth-ref={toothRef}>
        <span className="s3-tooth-number">{displayLabel ?? toothNumber(tooth)}</span>
        <span className="s3-tooth-name">{name ?? "Tooth"}</span>
        {chip ? (
          <span
            className={`s3-chip s3-chip-${chip.tone}`}
            data-testid="inspector-role"
            data-role={tooth.role}
            data-requires-review={tooth.requires_review ? "true" : "false"}
          >
            {chip.label}
          </span>
        ) : (
          <span data-testid="inspector-role" data-role={tooth.role} hidden />
        )}
      </header>
      <p className="s3-frame-note" data-testid="inspector-frame-note">
        {plan.acceptance_kind === "demo_not_accepted"
          ? "Visual preview only. Not a clinical tooth axis."
          : "Moves along this tooth's own axes."}
      </p>

      {blocked ? (
        <p
          className="s3-callout"
          role="status"
          data-testid="inspector-readonly"
          data-code={blocked}
        >
          {clinicalMessage(blocked)}
        </p>
      ) : null}
      {tooth.dofs_state === "OUT_OF_RANGE" ? (
        <p className="s3-callout" role="note" data-testid="inspector-out-of-range">
          Tip is beyond ±60°, so typed values are unavailable. The +/− steps still apply.
        </p>
      ) : null}
      {tooth.dofs_state === "NOT_AVAILABLE" && plan.acceptance_kind !== "demo_not_accepted" ? (
        <p className="s3-callout" role="note" data-testid="inspector-dofs-unavailable">
          No movement values are available for this tooth.
        </p>
      ) : null}
      {plan.acceptance_kind === "demo_not_accepted" ? (
        <p className="s3-callout" role="note" data-testid="inspector-demo-note">
          Drag the handle for a visual preview. These are not clinical measurements.
        </p>
      ) : null}
      {plan.acceptance_kind !== "demo_not_accepted" ? <CrownTopologyStatus crown={crown} /> : null}

      <form
        className="s3-dof-form"
        data-testid="inspector-fields"
        onSubmit={(event) => {
          event.preventDefault();
          apply();
        }}
      >
        <div className="s3-section-label">Movement</div>
        {DOF_ORDER.map((field) => {
          const meta = DOF_PRESENTATION[field];
          const server = dofs ? formatDof(field, dofs[field]) : "—";
          const id = `screen3-dof-${field}`;
          const pending = dofReviewPending(field, config);
          return (
            <div
              className={`s3-dof-row ${draft[field] !== undefined ? "is-draft" : ""}`}
              key={field}
              data-testid={`dof-row-${field}`}
            >
              <label htmlFor={id}>
                {meta.label}
                {pending ? (
                  <span
                    className="s3-review-dot"
                    title="Sign convention: clinical review pending"
                    aria-label="clinical review pending"
                  />
                ) : null}
              </label>
              <button
                type="button"
                className="s3-step"
                title={meta.minus}
                aria-label={`${meta.label}: step ${meta.minus}`}
                data-testid={`nudge-${field}-minus`}
                disabled={!nudgeEnabled}
                onClick={() => nudge(field, -1)}
              >
                −
              </button>
              <span className="s3-num">
                <input
                  id={id}
                  type="text"
                  inputMode="decimal"
                  data-testid={`dof-${field}`}
                  data-server-value={dofs ? String(dofs[field]) : ""}
                  value={draft[field] ?? server}
                  readOnly={!typedEnabled}
                  aria-readonly={!typedEnabled}
                  onChange={(event) => setDraft({ ...draft, [field]: event.target.value })}
                  onKeyDown={(event) => {
                    if (event.key === "Escape") {
                      event.preventDefault();
                      setDraft({});
                    }
                  }}
                />
                <small>{meta.unit}</small>
              </span>
              <button
                type="button"
                className="s3-step"
                title={meta.plus}
                aria-label={`${meta.label}: step ${meta.plus}`}
                data-testid={`nudge-${field}-plus`}
                disabled={!nudgeEnabled}
                onClick={() => nudge(field, 1)}
              >
                +
              </button>
            </div>
          );
        })}
        <div className="s3-step-row">
          <span className="s3-section-label">Step</span>
          <select
            className="s3-select"
            aria-label="Step in millimetres"
            data-testid="nudge-step-mm"
            value={mmStep}
            onChange={(event) => setMmStep(Number(event.target.value))}
          >
            {NUDGE_STEPS.mm.map((step) => (
              <option key={step} value={step}>
                {step} mm
              </option>
            ))}
          </select>
          <select
            className="s3-select"
            aria-label="Step in degrees"
            data-testid="nudge-step-deg"
            value={degStep}
            onChange={(event) => setDegStep(Number(event.target.value))}
          >
            {NUDGE_STEPS.deg.map((step) => (
              <option key={step} value={step}>
                {step}°
              </option>
            ))}
          </select>
        </div>
        <div className="s3-actions">
          <button
            type="button"
            className="secondary-button"
            data-testid="inspector-revert"
            disabled={touched.length === 0}
            onClick={() => setDraft({})}
          >
            Revert
          </button>
          <button
            type="submit"
            className="primary-button"
            data-testid="inspector-apply"
            disabled={!typedEnabled || touched.length === 0}
          >
            Apply
          </button>
        </div>
      </form>

      {notice ? (
        <p
          className={`s3-notice ${notice.kind === "error" ? "is-error" : ""}`}
          role={notice.kind === "error" ? "alert" : "status"}
          data-testid="inspector-notice"
          data-code={notice.code}
        >
          {notice.text}
        </p>
      ) : null}
      <ReviewPendingNote config={config} />
    </>,
    blocked ? "read_only" : "editable",
  );
}
