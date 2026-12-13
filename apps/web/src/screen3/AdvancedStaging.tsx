/**
 * Advanced staging: every moving tooth on the timeline's own stage axis.
 *
 * Docked above the treatment timeline while the Staging tool is open, one row per moving
 * tooth (grouped by arch, chart order) shows the stage it starts moving in, the stage it
 * reaches its target, the stages the engine needs for it under the per-stage limits, and
 * where it is at the current stage. The stage columns line up with the timeline rail
 * (`rail` is measured by the timeline), and one playhead runs through every row.
 *
 * Everything is read from the server's deterministic staging. Per-tooth clinical timing
 * (moving a tooth's start or finish) is not authored by the domain yet: the staging is
 * synchronous and its timing status requires review, so that control is shown as pending
 * and nothing is proposed or faked. Pointer and keyboard actions only call the timeline's
 * stage and selection callbacks (UI state); nothing here talks to the API.
 */

import {
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { chartOrder, toothName, toothNumber } from "./clinicalText";
import {
  stageRangeLabel,
  stageScale,
  toothStageState,
  type StagingOverview,
  type ToothStaging,
} from "./stagingProgress";
import type { ToothRef, ToothView } from "./types";

export interface RailBox {
  /** Left edge of stage 0 relative to the drawer, in px. */
  x: number;
  /** Distance from stage 0 to the last stage, in px. */
  width: number;
}

export interface AdvancedStagingProps {
  overview: StagingOverview;
  /** Moving teeth in display order (upper first, chart order). */
  teeth: readonly ToothStaging[];
  views: ReadonlyMap<ToothRef, ToothView>;
  stageIndex: number;
  last: number;
  selection: readonly ToothRef[];
  onSelect: (toothRef: ToothRef, additive: boolean) => void;
  onStage: (index: number) => void;
  onClose: () => void;
  onTimingWindow: (toothRef: ToothRef, window: [number, number] | null) => void;
  onEditTooth?: (toothRef: ToothRef) => void;
  editable?: boolean;
  mutating?: boolean;
  rail: RailBox | null;
}

function at(fraction: number): CSSProperties {
  return { "--s3-at": String(fraction) } as CSSProperties;
}

function cell(from: number, to: number, last: number): CSSProperties {
  return {
    "--s3-at": String(from / last),
    "--s3-span": String((to - from) / last),
  } as CSSProperties;
}

function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

function stateText(tooth: ToothStaging, stageIndex: number): string {
  switch (toothStageState(tooth, stageIndex)) {
    case "not-started":
      return "Not started";
    case "reached":
      return "At target";
    default:
      return `${Math.round((tooth.factors[stageIndex] ?? 0) * 100)}%`;
  }
}

function ToothRow({
  tooth,
  view,
  last,
  stageIndex,
  selected,
  onSelect,
}: {
  tooth: ToothStaging;
  view: ToothView | undefined;
  last: number;
  stageIndex: number;
  selected: boolean;
  onSelect: (additive: boolean) => void;
}) {
  const state = toothStageState(tooth, stageIndex);
  const number = toothNumber(view, tooth.toothRef);
  const name = toothName(view?.accepted_fdi);
  const range = stageRangeLabel(tooth.first, tooth.last);
  const cells: number[] = [];
  if (tooth.first !== null && tooth.last !== null) {
    for (let k = tooth.first; k <= tooth.last; k += 1) cells.push(k);
  }
  const needs = tooth.requiredStages;
  return (
    <div
      className={["s3-adv-row", `is-${state}`, selected ? "is-selected" : ""].join(" ").trim()}
      data-testid="screen3-advanced-tooth"
      data-tooth-ref={tooth.toothRef}
      data-first={tooth.first ?? ""}
      data-last={tooth.last ?? ""}
      data-required={needs ?? ""}
      data-state={state}
    >
      <div className="s3-adv-label">
        <button
          type="button"
          className="s3-adv-tooth"
          aria-pressed={selected}
          aria-label={`Select tooth ${number}`}
          data-testid="screen3-advanced-tooth-select"
          onClick={(event) => onSelect(event.shiftKey || event.ctrlKey || event.metaKey)}
        >
          {number}
        </button>
        <span className="s3-adv-name">{name ?? ""}</span>
        <span className="s3-adv-range" data-testid="screen3-advanced-tooth-range">
          {tooth.first !== null && tooth.last !== null
            ? tooth.first === tooth.last
              ? `${tooth.first}`
              : `${tooth.first}–${tooth.last}`
            : "—"}
        </span>
        <span
          className={`s3-adv-needs ${tooth.setsLength ? "sets-length" : ""}`}
          data-testid="screen3-advanced-tooth-needs"
          title={
            needs === null
              ? undefined
              : tooth.setsLength
                ? `Needs ${plural(needs, "stage", "stages")} at the stage limits: sets the treatment length`
                : `Needs ${plural(needs, "stage", "stages")} at the stage limits`
          }
        >
          {needs ?? "—"}
        </span>
      </div>
      <div
        className="s3-adv-track"

        data-tooth-track={tooth.toothRef}
        title={range ? `Tooth ${number}: ${range.toLowerCase()}` : undefined}
      >
        <span className="s3-adv-base" aria-hidden="true" />
        {cells.map((k) => (
          <span
            key={k}
            className={[
              "s3-adv-cell",
              k <= stageIndex ? "is-done" : "",
              k === stageIndex ? "is-current" : "",
            ]
              .filter(Boolean)
              .join(" ")}
            style={cell(k - 1, k, last)}
            data-stage={k}
            aria-hidden="true"
          />
        ))}
        {tooth.last !== null ? (
          <span
            className={`s3-adv-end ${stageIndex >= tooth.last ? "is-reached" : ""}`}
            style={at(tooth.last / last)}
            aria-hidden="true"
          />
        ) : null}
      </div>
      <span className="s3-adv-now" data-testid="screen3-advanced-tooth-now">
        {stateText(tooth, stageIndex)}
      </span>
    </div>
  );
}

export function AdvancedStaging({
  overview,
  teeth,
  views,
  stageIndex,
  last,
  selection,
  onSelect,
  onStage,
  onClose,
  onTimingWindow,
  onEditTooth,
  editable = false,
  mutating = false,
  rail,
}: AdvancedStagingProps) {
  const rulerRef = useRef<HTMLOListElement>(null);
  const rowsRef = useRef<HTMLDivElement>(null);
  const [editingSchedule, setEditingSchedule] = useState(false);
  const [scheduleStart, setScheduleStart] = useState(1);
  const [scheduleEnd, setScheduleEnd] = useState(last);
  const focused = selection.length === 1 ? selection[0] : null;

  // Keep the picked tooth's row in view (↑ / ↓ and viewport picks do not move focus).
  useEffect(() => {
    if (!focused) return;
    const tooth = teeth.find((item) => item.toothRef === focused);
    if (!tooth) return;
    setScheduleStart(tooth.first ?? 1);
    setScheduleEnd(tooth.last ?? last);
  }, [focused, last, teeth]);

  useEffect(() => {
    if (!focused) return;
    const rows = rowsRef.current?.querySelectorAll<HTMLElement>("[data-tooth-ref]") ?? [];
    const target = [...rows].find((row) => row.dataset.toothRef === focused);
    const body = rowsRef.current?.parentElement;
    if (!target || !body) return;
    const top = target.offsetTop;
    const bottom = top + target.offsetHeight;
    if (top < body.scrollTop) body.scrollTop = top;
    else if (bottom > body.scrollTop + body.clientHeight)
      body.scrollTop = bottom - body.clientHeight;
  }, [focused]);
  const dragging = useRef(false);
  const scale = stageScale(last);
  const lengthSetBy = teeth.filter((tooth) => tooth.setsLength);
  const span = overview.arches.reduce<{ first: number; last: number } | null>((range, arch) => {
    if (arch.first === null || arch.last === null) return range;
    return range
      ? { first: Math.min(range.first, arch.first), last: Math.max(range.last, arch.last) }
      : { first: arch.first, last: arch.last };
  }, null);
  const { timing, limits } = overview;
  const limitText =
    limits.translationMm !== null && limits.rotationDeg !== null
      ? `Stage limits ${limits.translationMm.toFixed(2)} mm · ${limits.rotationDeg.toFixed(1)}° per stage${
          limits.clinical ? "" : " (engineering defaults, not clinical limits)"
        }`
      : null;
  const style = rail
    ? ({ "--s3-rail-x": `${rail.x}px`, "--s3-rail-w": `${rail.width}px` } as CSSProperties)
    : undefined;

  const stageAt = (clientX: number): number | null => {
    const box = rulerRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0 || last <= 0) return null;
    const ratio = (clientX - box.left) / box.width;
    if (ratio < -0.05 || ratio > 1.05) return null;
    return Math.min(Math.max(Math.round(ratio * last), 0), last);
  };
  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const target = event.target as HTMLElement;
    if (target.closest("button")) return;
    const index = stageAt(event.clientX);
    if (index === null) return;
    const track = target.closest<HTMLElement>("[data-tooth-track]");
    const toothRef = track?.dataset.toothTrack;
    if (toothRef) onSelect(toothRef, event.shiftKey || event.ctrlKey || event.metaKey);
    onStage(index);
    dragging.current = true;
    event.currentTarget.setPointerCapture?.(event.pointerId);
  };
  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragging.current) return;
    const index = stageAt(event.clientX);
    if (index !== null && index !== stageIndex) onStage(index);
  };
  const endDrag = () => {
    dragging.current = false;
  };

  return (
    <div
      className="s3-adv"
      data-testid="screen3-advanced-staging"
      style={style}
      role="region"
      aria-label="Advanced staging"
    >
      <header className="s3-adv-head">
        <strong>Advanced staging</strong>
        <span className="s3-adv-summary" data-testid="screen3-advanced-summary">
          {plural(teeth.length, "tooth moves", "teeth move")}
          {span ? ` · ${stageRangeLabel(span.first, span.last)}` : ""}
          {lengthSetBy.length > 0
            ? ` · Length set by ${lengthSetBy
                .map((tooth) => toothNumber(views.get(tooth.toothRef), tooth.toothRef))
                .join(", ")}`
            : ""}
        </span>
        <span
          className="s3-adv-timing"
          data-testid="screen3-advanced-timing"
          data-mode={timing.mode ?? ""}
          data-status={timing.status ?? ""}
          title={limitText ?? undefined}
        >
          {timing.windows > 0
            ? "Per-tooth stage windows from the plan"
            : timing.mode === "SYNCHRONOUS"
              ? "All moving teeth progress together"
              : "Timing as staged by the server"}
        </span>
        <button
          type="button"
          className="s3-adv-pending"
          aria-pressed={editingSchedule}
          disabled={!editable || mutating}
          data-testid="screen3-advanced-timing-edit"
          title={editable ? "Edit separate start and finish stages for the selected tooth" : "Treatment mutations are read-only"}
          onClick={() => setEditingSchedule((open) => !open)}
        >
          Per-tooth timing
          <span className="s3-tool-tag">{timing.pending ? "Review" : "Staged"}</span>
        </button>
        <button
          type="button"
          className="s3-adv-close"
          aria-label="Close advanced staging"
          title="Close advanced staging"
          data-testid="screen3-advanced-close"
          onClick={onClose}
        >
          ×
        </button>
      </header>
      {editingSchedule ? (
        <div className="s3-adv-schedule" data-testid="screen3-advanced-schedule">
          <span>{focused ? `Tooth ${toothNumber(views.get(focused), focused)}` : "Select a moving tooth"}</span>
          <label>
            Start
            <input
              type="number"
              min={1}
              max={last}
              value={scheduleStart}
              disabled={!focused || mutating}
              data-testid="screen3-advanced-window-start"
              onChange={(event) => setScheduleStart(Math.min(last, Math.max(1, Number(event.target.value) || 1)))}
            />
          </label>
          <label>
            Finish
            <input
              type="number"
              min={scheduleStart}
              max={last}
              value={scheduleEnd}
              disabled={!focused || mutating}
              data-testid="screen3-advanced-window-end"
              onChange={(event) => setScheduleEnd(Math.min(last, Math.max(scheduleStart, Number(event.target.value) || scheduleStart)))}
            />
          </label>
          <button
            type="button"
            className="cad-tool-btn"
            disabled={
              !focused ||
              mutating ||
              scheduleStart > scheduleEnd ||
              (focused
                ? (teeth.find((item) => item.toothRef === focused)?.requiredStages ?? 0) >
                  scheduleEnd - scheduleStart + 1
                : true)
            }
            data-testid="screen3-advanced-window-apply"
            onClick={() => focused && onTimingWindow(focused, [scheduleStart, scheduleEnd])}
          >
            Apply separate stages
          </button>
          <button
            type="button"
            className="cad-tool-btn"
            disabled={!focused || mutating}
            data-testid="screen3-advanced-window-reset"
            onClick={() => focused && onTimingWindow(focused, null)}
          >
            Reset to synchronized
          </button>
          {focused && onEditTooth ? (
            <button
              type="button"
              className="cad-tool-btn"
              disabled={mutating}
              data-testid="screen3-advanced-edit-target"
              onClick={() => onEditTooth(focused)}
            >
              Edit tooth target
            </button>
          ) : null}
        </div>
      ) : null}
      <div className="s3-adv-cols">
        <div className="s3-adv-label">
          <span>Tooth</span>
          <span />
          <span title="Stage in which the tooth starts moving – stage in which it reaches its target">
            Moves
          </span>
          <span title={limitText ?? "Stages needed under the per-stage limits"}>Needs</span>
        </div>
        <ol ref={rulerRef} className="s3-adv-ruler" aria-hidden="true">
          {scale.map((k) => (
            <li key={k} style={at(k / last)} className={k === stageIndex ? "is-current" : ""}>
              {k}
            </li>
          ))}
        </ol>
        <span className="s3-adv-now" data-testid="screen3-advanced-stage">
          {stageIndex === 0 ? "Start" : stageIndex === last ? "Target" : `Stage ${stageIndex}`}
        </span>
      </div>
      <div className="s3-adv-body">
        <div
          ref={rowsRef}
          className="s3-adv-rows"

          aria-label="Tooth movement by stage"
          data-testid="screen3-advanced-rows"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
        >
          {overview.arches.map((arch) => {
            const own = teeth.filter((tooth) => tooth.arch === arch.arch);
            const still = [...overview.still[arch.arch]].sort(
              (a, b) => chartOrder(views.get(a)) - chartOrder(views.get(b)) || a.localeCompare(b),
            );
            const range = stageRangeLabel(arch.first, arch.last);
            return (
              <div
                key={arch.arch}
                className="s3-adv-group"

                data-arch={arch.arch}
                data-testid={`screen3-advanced-arch-${arch.arch}`}
              >
                <div className="s3-adv-arch">
                  <div className="s3-adv-label">
                    <strong>{arch.arch === "upper" ? "Upper" : "Lower"}</strong>
                    <span>
                      {own.length > 0
                        ? plural(own.length, "tooth moves", "teeth move")
                        : "No movement"}
                    </span>
                    <span>{range ? range.replace(/^Stages? /, "") : ""}</span>
                    <span />
                  </div>
                  <div className="s3-adv-track is-arch" aria-hidden="true">
                    {arch.active.map((active, k) =>
                      k === 0 || !active ? null : (
                        <span
                          key={k}
                          className={`s3-adv-cell ${k <= stageIndex ? "is-done" : ""}`}
                          style={cell(k - 1, k, last)}
                        />
                      ),
                    )}
                  </div>
                  <span className="s3-adv-now" />
                </div>
                {own.map((tooth) => (
                  <ToothRow
                    key={tooth.toothRef}
                    tooth={tooth}
                    view={views.get(tooth.toothRef)}
                    last={last}
                    stageIndex={stageIndex}
                    selected={selection.includes(tooth.toothRef)}
                    onSelect={(additive) => onSelect(tooth.toothRef, additive)}
                  />
                ))}
                {still.length > 0 ? (
                  <div className="s3-adv-still" data-testid={`screen3-advanced-still-${arch.arch}`}>
                    <span>Not moving</span>
                    {still.map((toothRef) => (
                      <button
                        key={toothRef}
                        type="button"
                        className={selection.includes(toothRef) ? "is-selected" : ""}
                        aria-pressed={selection.includes(toothRef)}
                        data-tooth-ref={toothRef}
                        onClick={(event) =>
                          onSelect(toothRef, event.shiftKey || event.ctrlKey || event.metaKey)
                        }
                      >
                        {toothNumber(views.get(toothRef), toothRef)}
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            );
          })}
          <span
            className="s3-adv-playhead"
            style={at(last > 0 ? stageIndex / last : 0)}
            data-testid="screen3-advanced-playhead"
            aria-hidden="true"
          />
        </div>
      </div>
    </div>
  );
}
