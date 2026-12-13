/**
 * Multi-tooth movement (blueprint §9.6): the same values for every selected tooth, each
 * applied in that tooth's OWN frame, as ONE server version (`POST /edits/batch`).
 *
 * - ± steps send one tooth-frame increment per tooth, built with that tooth's mesial
 *   sign, so the same value is the same clinical motion in every quadrant.
 * - Typed entry adds the same DOF delta to each tooth's server-derived DOFs and sends one
 *   numeric item per tooth; the server rebuilds each pose in that tooth's frame.
 * - There is no shared or world frame and no multi-tooth gizmo.
 * - The batch moves all selected teeth or none: any locked, excluded or review-locked
 *   tooth makes it read-only; no tooth is skipped silently.
 */

import { useEffect, useState } from "react";
import {
  clinicalMessage,
  DOF_ORDER,
  DOF_PRESENTATION,
  dofReviewPending,
  toothNumber,
} from "./clinicalText";
import {
  DOF_FIELDS,
  NUDGE_STEPS,
  batchDeltaDescription,
  batchDeltaItems,
  batchNudgeDescription,
  batchNudgeItems,
  batchRefusals,
  isLinearDof,
  type DofField,
} from "./movement";
import { ReviewPendingNote } from "./inspectorParts";
import {
  mutationsAllowed,
  toothView,
  usePlanningState,
  type MutationOutcome,
  type PlanningStore,
} from "./planningStore";
import type { ToothRef, ToothView } from "./types";

export interface BatchInspectorProps {
  planning: PlanningStore;
  toothRefs: readonly ToothRef[];
}

interface Notice {
  kind: "ok" | "error";
  code: string;
  text: string;
}

function noticeFor(outcome: MutationOutcome): Notice {
  switch (outcome.status) {
    case "committed":
      return {
        kind: "ok",
        code: outcome.idempotent ? "idempotent" : "committed",
        text: `Saved: ${outcome.changedTeeth.length} teeth moved.`,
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

export function BatchInspector({ planning, toothRefs }: BatchInspectorProps) {
  const plan = usePlanningState(planning, (state) => state.plan);
  const frames = usePlanningState(planning, (state) => state.frames);
  const mutating = usePlanningState(planning, (state) => state.mutating);
  const allowed = usePlanningState(planning, mutationsAllowed);
  const [draft, setDraft] = useState<Partial<Record<DofField, string>>>({});
  const [notice, setNotice] = useState<Notice | null>(null);
  const [mmStep, setMmStep] = useState<number>(NUDGE_STEPS.mm[1]);
  const [degStep, setDegStep] = useState<number>(NUDGE_STEPS.deg[1]);
  const selectionKey = toothRefs.join("|");

  useEffect(() => {
    setDraft({});
    setNotice(null);
  }, [selectionKey]);

  if (!plan) return null;
  const state = planning.getState();
  const teeth = toothRefs
    .map((ref) => toothView(state, ref))
    .filter((tooth): tooth is ToothView => tooth !== null);
  const refusals = batchRefusals(toothRefs, (ref) => ({
    tooth: toothView(state, ref),
    frame: frames?.tooth_frames[ref],
  }));
  const refusalOf = new Map(refusals.map((item) => [item.tooth_ref, item.code]));
  const blocked = refusals[0]?.code ?? (allowed ? null : "mutations_not_allowed");
  const busy = mutating !== null;
  const nudgeEnabled = !blocked && !busy;
  const dofsMissing = teeth.some((tooth) => tooth.dofs === null);
  const config = plan.convention_config;

  const delta: Partial<Record<DofField, number>> = {};
  let invalid: DofField | null = null;
  for (const field of DOF_FIELDS) {
    const text = draft[field]?.trim();
    if (!text) continue;
    const value = Number(text);
    if (!Number.isFinite(value)) invalid ??= field;
    else if (value !== 0) delta[field] = value;
  }
  const hasDelta = Object.keys(delta).length > 0;
  const typedEnabled = nudgeEnabled && !dofsMissing && hasDelta && invalid === null;

  const run = async (action: Promise<MutationOutcome>) => {
    const outcome = await action;
    setNotice(noticeFor(outcome));
    if (outcome.status === "committed") setDraft({});
  };

  const nudge = (field: DofField, direction: 1 | -1) => {
    if (!nudgeEnabled || !frames) return;
    const amount = direction * (isLinearDof(field) ? mmStep : degStep);
    const items = batchNudgeItems(
      toothRefs,
      frames.tooth_frames,
      field,
      amount,
      config.rotation_sign,
    );
    void run(planning.batchEdit(items, batchNudgeDescription(field, amount, toothRefs.length)));
  };

  const apply = () => {
    if (invalid) {
      setNotice({
        kind: "error",
        code: "dofs_invalid",
        text: `${DOF_PRESENTATION[invalid].label}: enter a number.`,
      });
      return;
    }
    if (!typedEnabled) return;
    const items = batchDeltaItems(teeth, delta, config.config_id);
    void run(planning.batchEdit(items, batchDeltaDescription(delta, teeth.length)));
  };

  const blockedTeeth = refusals.map((item) =>
    toothNumber(toothView(state, item.tooth_ref), item.tooth_ref),
  );
  return (
    <div
      className="s3-batch"
      data-testid="batch-inspector"
      data-state={blocked ? "read_only" : "editable"}
    >
      <header className="s3-tooth-head">
        <span className="s3-tooth-number" data-testid="inspector-multi">
          {toothRefs.length}
        </span>
        <span className="s3-tooth-name">Multiple teeth selected</span>
      </header>
      <p className="s3-frame-note" data-testid="batch-frame-note">
        {plan.acceptance_kind === "demo_not_accepted"
          ? "Visual preview of the selected teeth. Not a clinical prescription."
          : "Each tooth moves the same amount along its own axes (mesial, buccal, occlusal), not in one shared direction."}
      </p>
      <ul className="s3-chip-list" data-testid="batch-teeth">
        {toothRefs.map((ref) => {
          const tooth = toothView(state, ref);
          const frame = frames?.tooth_frames[ref];
          const code = refusalOf.get(ref);
          return (
            <li
              key={ref}
              className={`s3-chip ${code ? "s3-chip-locked" : ""}`}
              data-testid="batch-tooth"
              data-tooth-ref={ref}
              data-mesial-sign={frame?.mesial_sign ?? ""}
              data-quadrant={frame?.quadrant ?? ""}
              data-code={code ?? ""}
              title={code ? clinicalMessage(code) : undefined}
            >
              {toothNumber(tooth, ref)}
            </li>
          );
        })}
      </ul>

      {blocked ? (
        <p className="s3-callout" role="status" data-testid="batch-readonly" data-code={blocked}>
          {refusals.length > 0
            ? `${blockedTeeth.join(", ")} cannot move. A group moves together, so deselect ${
                refusals.length === 1 ? "it" : "them"
              } to continue.`
            : clinicalMessage(blocked)}
        </p>
      ) : null}
      {dofsMissing ? (
        <p className="s3-callout" role="note" data-testid="batch-dofs-unavailable">
          {clinicalMessage("dofs_unavailable")}
        </p>
      ) : null}

      <form
        className="s3-dof-form"
        data-testid="batch-fields"
        onSubmit={(event) => {
          event.preventDefault();
          apply();
        }}
      >
        <div className="s3-section-label">Add to each tooth</div>
        {DOF_ORDER.map((field) => {
          const meta = DOF_PRESENTATION[field];
          return (
            <div key={field} className="s3-dof-row" data-testid={`batch-row-${field}`}>
              <label htmlFor={`screen3-batch-${field}`}>
                {meta.label}
                {dofReviewPending(field, config) ? (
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
                aria-label={`${meta.label}: step ${meta.minus} on every selected tooth`}
                data-testid={`batch-nudge-${field}-minus`}
                disabled={!nudgeEnabled}
                onClick={() => nudge(field, -1)}
              >
                −
              </button>
              <span className="s3-num">
                <input
                  id={`screen3-batch-${field}`}
                  type="text"
                  inputMode="decimal"
                  placeholder="0"
                  data-testid={`batch-delta-${field}`}
                  value={draft[field] ?? ""}
                  readOnly={!nudgeEnabled || dofsMissing}
                  onChange={(event) => setDraft({ ...draft, [field]: event.target.value })}
                />
                <small>{meta.unit}</small>
              </span>
              <button
                type="button"
                className="s3-step"
                title={meta.plus}
                aria-label={`${meta.label}: step ${meta.plus} on every selected tooth`}
                data-testid={`batch-nudge-${field}-plus`}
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
            data-testid="batch-step-mm"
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
            data-testid="batch-step-deg"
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
            data-testid="batch-revert"
            disabled={Object.keys(draft).length === 0}
            onClick={() => setDraft({})}
          >
            Revert
          </button>
          <button
            type="submit"
            className="primary-button"
            data-testid="batch-apply"
            disabled={!typedEnabled && invalid === null}
          >
            Apply to {toothRefs.length} teeth
          </button>
        </div>
      </form>

      {notice ? (
        <p
          className={`s3-notice ${notice.kind === "error" ? "is-error" : ""}`}
          role={notice.kind === "error" ? "alert" : "status"}
          data-testid="batch-notice"
          data-code={notice.code}
        >
          {notice.text}
        </p>
      ) : null}
      <ReviewPendingNote config={config} />
    </div>
  );
}
