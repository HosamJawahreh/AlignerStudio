/**
 * Staging tool body: the treatment from Start to Target at a glance.
 *
 * - Where the doctor is (stage, meaning, share of the planned movement) and the three
 *   parts of the treatment (Start, treatment stages, Target), each a jump target.
 * - Per arch: how many teeth move and in which stages.
 * - Per moving tooth: its stage window, how far it has come at the current stage and its
 *   total movement (straight-line translation and rotation angle from the staging poses).
 * - For the selected tooth: where it is now, the stages it needs under the stage limits and
 *   its largest step; clinical per-tooth timing is shown as pending, never proposed.
 * - The switch for Advanced staging, the tooth-by-stage table docked over the timeline.
 *
 * Jumps and tooth picks only call `planning.setStageIndex` / `planning.select` (UI state);
 * nothing here edits the plan or talks to the API.
 */

import { useMemo, type CSSProperties, type PointerEvent as ReactPointerEvent } from "react";
import { chartOrder, toothName, toothNumber } from "./clinicalText";
import { usePlanningState, type PlanningStore } from "./planningStore";
import { stageMeaning } from "./Screen3Timeline";
import {
  sortTeeth,
  stagePhase,
  stageRangeLabel,
  stagingOverview,
  toothStageState,
  type ToothStaging,
} from "./stagingProgress";
import type { Arch, ToothRef, ToothView } from "./types";

export interface StagingPanelProps {
  planning: PlanningStore;
  ghosts: boolean;
  onGhosts: (visible: boolean) => void;
  advanced?: boolean;
  onAdvanced?: (open: boolean) => void;
}

function mm(value: number): string {
  return `${value.toFixed(2)} mm`;
}

function deg(value: number): string {
  return `${value.toFixed(1)}°`;
}

function ToothRow({
  tooth,
  view,
  last,
  stageIndex,
  selected,
  onSelect,
  onStage,
}: {
  tooth: ToothStaging;
  view: ToothView | undefined;
  last: number;
  stageIndex: number;
  selected: boolean;
  onSelect: (additive: boolean) => void;
  onStage: (index: number) => void;
}) {
  const factor = tooth.factors[stageIndex] ?? 0;
  const span = tooth.first !== null && tooth.last !== null ? tooth.last - tooth.first + 1 : 1;
  const done =
    tooth.first === null ? 0 : Math.min(Math.max((stageIndex - tooth.first + 1) / span, 0), 1);
  const number = toothNumber(view, tooth.toothRef);
  const range = stageRangeLabel(tooth.first, tooth.last);
  const jump = (event: ReactPointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    if (box.width <= 0) return;
    const ratio = (event.clientX - box.left) / box.width;
    onStage(Math.min(Math.max(Math.round(ratio * last), 0), last));
  };
  return (
    <li
      className={`s3-tooth-stage ${selected ? "is-selected" : ""} ${done >= 1 ? "is-complete" : ""}`}
      data-testid="screen3-staging-tooth"
      data-tooth-ref={tooth.toothRef}
      data-first={tooth.first ?? ""}
      data-last={tooth.last ?? ""}
    >
      <button
        type="button"
        className="s3-tooth-stage-number"
        aria-pressed={selected}
        title={toothName(view?.accepted_fdi) ?? undefined}
        onClick={(event) => onSelect(event.shiftKey || event.ctrlKey || event.metaKey)}
      >
        {number}
      </button>
      <div
        className="s3-tooth-stage-bar"
        role="presentation"
        title={range ? `Moves in ${range.toLowerCase()}` : undefined}
        onPointerDown={jump}
      >
        {tooth.first !== null && tooth.last !== null ? (
          <span
            className="s3-tooth-stage-window"
            style={
              {
                "--s3-from": String((tooth.first - 1) / last),
                "--s3-to": String(tooth.last / last),
                "--s3-done": String(done),
              } as CSSProperties
            }
          />
        ) : null}
        <span
          className="s3-tooth-stage-done"
          style={{ "--s3-at": String(stageIndex / last) } as CSSProperties}
        />
      </div>
      <span className="s3-tooth-stage-amount" data-testid="screen3-staging-tooth-amount">
        {Math.round(factor * 100)}%
      </span>
    </li>
  );
}

function focusState(tooth: ToothStaging, stageIndex: number): string {
  switch (toothStageState(tooth, stageIndex)) {
    case "not-started":
      return `Not started · starts moving in stage ${tooth.first}`;
    case "reached":
      return `At target · reached in stage ${tooth.last}`;
    default:
      return `Moving · ${Math.round((tooth.factors[stageIndex] ?? 0) * 100)}% at this stage`;
  }
}

export function StagingPanel({
  planning,
  ghosts,
  onGhosts,
  advanced = false,
  onAdvanced,
}: StagingPanelProps) {
  const staging = usePlanningState(planning, (state) => state.staging);
  const plan = usePlanningState(planning, (state) => state.plan);
  const stageIndex = usePlanningState(planning, (state) => state.stageIndex);
  const selection = usePlanningState(planning, (state) => state.selection);
  const views = useMemo(
    () => new Map<ToothRef, ToothView>((plan?.teeth ?? []).map((t) => [t.tooth_ref, t])),
    [plan],
  );
  const archOf = useMemo(
    () => new Map<ToothRef, Arch>([...views].map(([ref, tooth]) => [ref, tooth.arch])),
    [views],
  );
  const overview = useMemo(() => stagingOverview(staging, archOf), [staging, archOf]);
  const count = staging?.stage_count ?? 0;
  const last = Math.max(count - 1, 0);
  const planned = last > 0;
  const at = stagePhase(stageIndex, count);
  const percent = Math.round((overview.progress.progress[stageIndex] ?? 0) * 100);
  const sorted = useMemo(
    () => sortTeeth(overview.teeth, (ref) => chartOrder(views.get(ref))),
    [overview.teeth, views],
  );
  const focusRef = selection.length === 1 ? selection[0] : null;
  const focusTooth = focusRef ? overview.teeth.find((t) => t.toothRef === focusRef) : undefined;
  const focusView = focusRef ? views.get(focusRef) : undefined;
  const demo = plan?.acceptance_kind === "demo_not_accepted";
  const go = (index: number) => planning.setStageIndex(index);

  return (
    <div className="s3-staging" data-testid="screen3-staging-panel" data-at={at}>
      <div className="s3-staging-now" data-testid="screen3-staging-now">
        <div className="s3-staging-now-head">
          <strong>{planned && at === "target" ? "Target" : `Stage ${stageIndex}`}</strong>
          <span>{planned ? `of ${last} stages` : "No stages yet"}</span>
        </div>
        <span className={`s3-staging-now-meaning is-${at}`}>
          {planned
            ? demo
              ? at === "target"
                ? "Visual target"
                : at === "start"
                  ? "Imported segmentation"
                  : `Visual step · ${percent}%`
              : stageMeaning(stageIndex, count, percent)
            : "Starting position"}
        </span>
        {planned ? (
          <span className="s3-staging-now-bar" aria-hidden="true">
            <span style={{ "--s3-at": String(percent / 100) } as CSSProperties} />
          </span>
        ) : null}
      </div>

      <ol className="s3-stage-legend" data-testid="screen3-staging-legend" data-at={at}>
        <li className={`is-start ${at === "start" ? "is-here" : ""}`}>
          <button
            type="button"
            data-testid="screen3-staging-go-start"
            onClick={() => go(0)}
            aria-current={at === "start" ? "step" : undefined}
          >
            <span className="s3-legend-mark" aria-hidden="true" />
            <strong>Start · Stage 0</strong>
            <span>
              {demo
                ? "Imported segmentation. Not clinically accepted."
                : "Accepted teeth from Verify Teeth"}
            </span>
          </button>
        </li>
        <li className={`is-progress ${at === "progress" ? "is-here" : ""}`}>
          <button
            type="button"
            data-testid="screen3-staging-go-stages"
            disabled={last < 2}
            onClick={() => go(at === "progress" ? stageIndex : 1)}
            aria-current={at === "progress" ? "step" : undefined}
          >
            <span className="s3-legend-mark" aria-hidden="true" />
            <strong>
              {!planned
                ? "Treatment stages"
                : last > 1
                  ? `Stages 1–${last - 1}`
                  : "No intermediate stages"}
            </strong>
            <span>
              {planned
                ? demo && overview.progress.plannedTeeth === 0
                  ? "No preview movement yet"
                  : `${overview.progress.plannedTeeth} ${overview.progress.plannedTeeth === 1 ? "tooth moves" : "teeth move"} step by step`
                : "No movement planned yet"}
            </span>
          </button>
        </li>
        <li className={`is-target ${at === "target" && planned ? "is-here" : ""}`}>
          <button
            type="button"
            data-testid="screen3-staging-go-target"
            disabled={!planned}
            onClick={() => go(last)}
            aria-current={at === "target" && planned ? "step" : undefined}
          >
            <span className="s3-legend-mark" aria-hidden="true" />
            <strong>{planned ? `Target · Stage ${last}` : "Target"}</strong>
            <span>
              {demo
                ? "Visual target. Not a clinical prescription."
                : "Final planned positions, set in Movement"}
            </span>
          </button>
        </li>
      </ol>

      {overview.arches.length > 0 ? (
        <dl className="s3-staging-arches" data-testid="screen3-staging-arches">
          {overview.arches.map((arch) => {
            const range = stageRangeLabel(arch.first, arch.last);
            return (
              <div key={arch.arch} data-arch={arch.arch}>
                <dt>{arch.arch === "upper" ? "Upper" : "Lower"}</dt>
                <dd>
                  {range
                    ? `${arch.movingTeeth} ${arch.movingTeeth === 1 ? "tooth" : "teeth"} · ${range}`
                    : "No movement"}
                </dd>
              </div>
            );
          })}
          {planned ? (
            <div data-testid="screen3-staging-timing" data-status={overview.timing.status ?? ""}>
              <dt>Timing</dt>
              <dd>
                {demo
                  ? "Visual preview"
                  : overview.timing.mode === "SYNCHRONOUS"
                    ? "Teeth move together"
                    : "As staged"}
                <span
                  className="s3-tool-tag"
                  title={
                    demo
                      ? "Demo playback only"
                      : "Per-tooth clinical timing requires review"
                  }
                >
                  {demo ? "Not clinical" : "Per-tooth pending"}
                </span>
              </dd>
            </div>
          ) : null}
        </dl>
      ) : null}

      {onAdvanced ? (
        <button
          type="button"
          className={`cad-tool-btn s3-staging-advanced ${advanced ? "is-active" : ""}`}
          aria-pressed={advanced}
          disabled={!planned}
          data-testid="screen3-staging-advanced"
          onClick={() => onAdvanced(!advanced)}
        >
          {advanced ? "Hide advanced staging" : "Advanced staging"}
        </button>
      ) : null}

      {sorted.length > 0 ? (
        <section className="s3-staging-teeth" aria-label="Tooth movement by stage">
          <div className="s3-section-label s3-staging-teeth-head">
            <span>Tooth movement by stage</span>
            <span>Done</span>
          </div>
          <ol data-testid="screen3-staging-teeth">
            {sorted.map((tooth) => (
              <ToothRow
                key={tooth.toothRef}
                tooth={tooth}
                view={views.get(tooth.toothRef)}
                last={last}
                stageIndex={stageIndex}
                selected={selection.includes(tooth.toothRef)}
                onSelect={(additive) =>
                  planning.select(tooth.toothRef, additive ? "toggle" : "replace")
                }
                onStage={go}
              />
            ))}
          </ol>
        </section>
      ) : null}

      {focusRef ? (
        <div className="s3-staging-focus" data-testid="screen3-staging-focus">
          <strong>Tooth {toothNumber(focusView, focusRef)}</strong>
          {focusTooth ? (
            <>
              <span
                className="s3-staging-focus-state"
                data-testid="screen3-staging-focus-state"
                data-state={toothStageState(focusTooth, stageIndex)}
              >
                {focusState(focusTooth, stageIndex)}
              </span>
              <span data-testid="screen3-staging-focus-range">
                Moves in {(stageRangeLabel(focusTooth.first, focusTooth.last) ?? "").toLowerCase()}
                {focusTooth.requiredStages !== null
                  ? ` · needs ${focusTooth.requiredStages} at the stage limits`
                  : ""}
              </span>
              {focusTooth.setsLength ? (
                <span className="s3-staging-focus-pace" data-testid="screen3-staging-focus-pace">
                  Sets the treatment length
                </span>
              ) : null}
              <table className="s3-table">
                <thead>
                  <tr>
                    <th />
                    <th>At this stage</th>
                    <th>Target</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Translation</td>
                    <td data-testid="screen3-staging-focus-translation">
                      {mm(focusTooth.targetTranslationMm * (focusTooth.factors[stageIndex] ?? 0))}
                    </td>
                    <td>{mm(focusTooth.targetTranslationMm)}</td>
                  </tr>
                  <tr>
                    <td>Rotation</td>
                    <td data-testid="screen3-staging-focus-rotation">
                      {deg(focusTooth.targetRotationDeg * (focusTooth.factors[stageIndex] ?? 0))}
                    </td>
                    <td>{deg(focusTooth.targetRotationDeg)}</td>
                  </tr>
                  <tr>
                    <td>Largest step</td>
                    <td colSpan={2} data-testid="screen3-staging-focus-step">
                      {mm(focusTooth.stepTranslationMm)} · {deg(focusTooth.stepRotationDeg)} per
                      stage
                    </td>
                  </tr>
                </tbody>
              </table>
            </>
          ) : (
            <span>Does not move in this plan.</span>
          )}
        </div>
      ) : null}

      <label className="s3-check">
        <input
          type="checkbox"
          data-testid="screen3-ghosts"
          checked={ghosts}
          onChange={(event) => onGhosts(event.target.checked)}
        />
        Show target outline
      </label>
      <p className="cad-tool-status" data-testid="screen3-staging-hint">
        {planned
          ? "Space plays or pauses · ← → step · Home / End jump to Start / Target · ↑ ↓ choose a moving tooth."
          : "Open Movement and move teeth to define the target."}
      </p>
    </div>
  );
}
