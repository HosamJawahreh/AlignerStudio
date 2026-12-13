/**
 * Screen 3 treatment timeline over the head staging (blueprint §9.7).
 *
 * The strip reads START → treatment progression → TARGET: Stage 0 is the accepted
 * starting position, the last stage is the target set in Movement, and the stages between
 * are the server's deterministic steps. One lane per arch shows in which stages that arch
 * moves, with its own start and finish markers, under a numbered stage scale and one
 * playhead. Scrub, step and play only call `planning.setStageIndex`, which
 * `Screen3Viewport` maps onto `PoseScene.setStage` (matrices only). Nothing here talks to
 * the API: once the staging document is loaded, playback is entirely local. Stage ids are
 * the server's deterministic `stage_id`s (data attributes only, never shown). Playback
 * speed and looping are viewing preferences; clinical timing stays a pending decision.
 *
 * A selected tooth is drawn onto the strip: a band over the stages in which it moves and
 * its own window, filled up to the current stage, inside its arch lane. While Staging is
 * open, Advanced staging docks the tooth-by-stage table above the strip on the same axis.
 *
 * The legacy `components/StageTimeline.tsx` is not wrapped: it renders IPR, contact and
 * legacy smart-staging summaries from `ReviewStage` meshes that a pose-only staging does
 * not have, and Screen 3 must not show IPR or timing UI yet.
 */

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import { AdvancedStaging, type RailBox } from "./AdvancedStaging";
import { chartOrder, toothNumber } from "./clinicalText";
import { mutationsAllowed, usePlanningState, type PlanningStore } from "./planningStore";
import {
  sortTeeth,
  stagePhase,
  stageRangeLabel,
  stageScale,
  stagingOverview,
  toothStageState,
  unionRange,
  type ArchStaging,
  type ToothStaging,
} from "./stagingProgress";
import type { Arch, ToothRef, ToothView } from "./types";

export const DEFAULT_STAGE_INTERVAL_MS = 900;

/** Viewing speeds for playback (multiplies the stage rate; not clinical timing). */
export const PLAYBACK_SPEEDS = [0.5, 1, 2] as const;
export type PlaybackSpeed = (typeof PLAYBACK_SPEEDS)[number];

/** Half the scrub thumb: markers sit where the native range input maps each value. */
const THUMB_HALF_PX = 9;

export interface Screen3TimelineProps {
  planning: PlanningStore;
  /** Time between stages during playback at 1× (UI configuration, not clinical timing). */
  intervalMs?: number;
  requestFrame?: (callback: (time: number) => void) => number;
  cancelFrame?: (handle: number) => void;
  now?: () => number;
  className?: string;
  /** Stages with a validation finding on the current plan, for a tick marker. */
  findingStages?: ReadonlyMap<number, "collision" | "contact">;
  /** The open tool: Staging makes the strip the primary workflow; Movement edits the target. */
  focus?: "staging" | "movement" | null;
  /** Target outline over the current stage (presentation only). */
  ghosts?: boolean;
  onGhosts?: (visible: boolean) => void;
  /** Advanced staging table docked above the strip (shown while Staging is open). */
  advanced?: boolean;
  onAdvanced?: (open: boolean) => void;
  onEditTooth?: (toothRef: ToothRef) => void;
}

type IconName = "first" | "prev" | "play" | "pause" | "next" | "last" | "loop" | "outline" | "rows";

const ICON_PATHS: Record<IconName, string> = {
  first: "M3 2.5h1.6v9H3zM12 2.5v9L5.6 7z",
  prev: "M10.5 2.5v9L4 7z",
  play: "M4.5 2.2v9.6L12 7z",
  pause: "M3.8 2.5h2.3v9H3.8zM7.9 2.5h2.3v9H7.9z",
  next: "M3.5 2.5v9L10 7z",
  last: "M9.4 2.5H11v9H9.4zM2 2.5v9L8.4 7z",
  loop: "M3 6.2A3.6 3.6 0 0 1 6.6 2.6h3.2V1l2.4 2.4-2.4 2.4V4.2H6.6a2 2 0 0 0-2 2v.6H3zM11 7.8a3.6 3.6 0 0 1-3.6 3.6H4.2V13l-2.4-2.4 2.4-2.4v1.6h3.2a2 2 0 0 0 2-2v-.6H11z",
  outline:
    "M7 1.8c-2.9 0-5.2 2.4-5.2 5.2S4.1 12.2 7 12.2s5.2-2.3 5.2-5.2S9.9 1.8 7 1.8zm0 1.5a3.7 3.7 0 1 1 0 7.4 3.7 3.7 0 0 1 0-7.4z",
  rows: "M1.5 2.5h3v1.6h-3zM5.8 2.5h6.7v1.6H5.8zM1.5 6.2h3v1.6h-3zM7.2 6.2h5.3v1.6H7.2zM1.5 9.9h3v1.6h-3zM5.8 9.9h4.4v1.6H5.8z",
};

function Icon({ name }: { name: IconName }) {
  return (
    <svg className="s3-icon-glyph" viewBox="0 0 14 14" aria-hidden="true" focusable="false">
      <path d={ICON_PATHS[name]} fill="currentColor" fillRule="evenodd" />
    </svg>
  );
}

const defaultRequestFrame = (callback: (time: number) => void): number =>
  typeof requestAnimationFrame === "function"
    ? requestAnimationFrame(callback)
    : (setTimeout(() => callback(Date.now()), 16) as unknown as number);
const defaultCancelFrame = (handle: number): void => {
  if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(handle);
  else clearTimeout(handle);
};
const defaultNow = (): number =>
  typeof performance !== "undefined" ? performance.now() : Date.now();

export function stageName(index: number, count: number): string {
  if (index === 0) return "Starting position";
  if (index === count - 1) return "Target";
  return `Stage ${index}`;
}

/** Doctor-facing meaning of a stage: Starting position, Treatment stage, Final position. */
export function stageMeaning(index: number, count: number, percent: number): string {
  switch (stagePhase(index, count)) {
    case "start":
      return "Starting position";
    case "target":
      return "Final planned position";
    default:
      return `Treatment stage · ${percent}% of movement`;
  }
}

function at(fraction: number): CSSProperties {
  return { "--s3-at": String(fraction) } as CSSProperties;
}

function span(from: number, to: number, last: number): CSSProperties {
  return {
    "--s3-at": String(from / last),
    "--s3-span": String((to - from) / last),
  } as CSSProperties;
}

/** Keys that belong to the focused control (typing, Space on a button), not to the timeline. */
function ownsKey(target: EventTarget | null, key: string): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return true;
  return key === " " && ["BUTTON", "SUMMARY", "A"].includes(target.tagName);
}

function ArchLane({
  lane,
  last,
  stageIndex,
  focus,
}: {
  lane: ArchStaging;
  last: number;
  stageIndex: number;
  /** Stages in which the selected teeth of this arch move. */
  focus: { first: number; last: number } | null;
}) {
  const label = lane.arch === "upper" ? "Upper" : "Lower";
  const range = stageRangeLabel(lane.first, lane.last);
  return (
    <div
      className={`s3-lane ${range ? "" : "is-still"}`}
      data-arch={lane.arch}
      data-first={lane.first ?? ""}
      data-last={lane.last ?? ""}
      data-testid={`screen3-timeline-lane-${lane.arch}`}
      title={range ? `${label}: moves in ${range.toLowerCase()}` : `${label}: no movement`}
    >
      <div className="s3-lane-base" aria-hidden="true" />
      {lane.active.map((active, k) =>
        k === 0 || !active ? null : (
          <span
            key={k}
            className={[
              "s3-lane-cell",
              k <= stageIndex ? "is-done" : "",
              k === stageIndex ? "is-current" : "",
            ]
              .filter(Boolean)
              .join(" ")}
            style={span(k - 1, k, last)}
            data-stage={k}
            aria-hidden="true"
          />
        ),
      )}
      <span className="s3-lane-pin is-start" style={at(0)} aria-hidden="true" />
      {lane.last !== null ? (
        <span
          className={`s3-lane-pin is-end ${stageIndex >= lane.last ? "is-reached" : ""}`}
          style={at(lane.last / last)}
          data-testid={`screen3-timeline-lane-${lane.arch}-end`}
          aria-hidden="true"
        />
      ) : (
        <span className="s3-lane-still">No movement</span>
      )}
      {focus ? (
        <span
          className="s3-lane-focus"
          style={
            {
              ...span(focus.first - 1, focus.last, last),
              "--s3-done": String(
                Math.min(
                  Math.max((stageIndex - focus.first + 1) / (focus.last - focus.first + 1), 0),
                  1,
                ),
              ),
            } as CSSProperties
          }
          data-testid={`screen3-timeline-lane-${lane.arch}-focus`}
          data-first={focus.first}
          data-last={focus.last}
          aria-hidden="true"
        />
      ) : null}
    </div>
  );
}

/** Contextual identity of the selection on the strip: "Tooth 13 · Stages 1–9 · 40%". */
function selectionText(
  selection: readonly ToothRef[],
  moving: readonly ToothStaging[],
  views: ReadonlyMap<ToothRef, ToothView>,
  stageIndex: number,
): string | null {
  if (selection.length === 0) return null;
  if (selection.length === 1) {
    const ref = selection[0];
    const label = `Tooth ${toothNumber(views.get(ref), ref)}`;
    const tooth = moving.find((item) => item.toothRef === ref);
    if (!tooth) return `${label} · does not move`;
    const range = stageRangeLabel(tooth.first, tooth.last);
    const state = toothStageState(tooth, stageIndex);
    const where =
      state === "not-started"
        ? "not started"
        : state === "reached"
          ? "at target"
          : `${Math.round((tooth.factors[stageIndex] ?? 0) * 100)}%`;
    return `${label} · ${range ?? ""} · ${where}`;
  }
  const range = unionRange(moving.filter((tooth) => selection.includes(tooth.toothRef)));
  const label = `${selection.length} teeth`;
  return range
    ? `${label} · ${stageRangeLabel(range.first, range.last)}`
    : `${label} · no movement`;
}

export function Screen3Timeline({
  planning,
  intervalMs = DEFAULT_STAGE_INTERVAL_MS,
  requestFrame = defaultRequestFrame,
  cancelFrame = defaultCancelFrame,
  now = defaultNow,
  className,
  findingStages,
  focus = null,
  ghosts,
  onGhosts,
  advanced = false,
  onAdvanced,
  onEditTooth,
}: Screen3TimelineProps) {
  const staging = usePlanningState(planning, (state) => state.staging);
  const plan = usePlanningState(planning, (state) => state.plan);
  const stageIndex = usePlanningState(planning, (state) => state.stageIndex);
  const selection = usePlanningState(planning, (state) => state.selection);
  const editable = usePlanningState(planning, mutationsAllowed);
  const mutating = usePlanningState(planning, (state) => state.mutating !== null);
  const sectionRef = useRef<HTMLElement>(null);
  const railRef = useRef<HTMLDivElement>(null);
  const [railBox, setRailBox] = useState<RailBox | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [loop, setLoop] = useState(false);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const stagingId = staging?.staging_id ?? null;
  const count = staging?.stage_count ?? 0;
  const last = Math.max(count - 1, 0);
  const demo = plan?.acceptance_kind === "demo_not_accepted";
  const frameRef = useRef({ requestFrame, cancelFrame, now, intervalMs, speed, loop });
  frameRef.current = { requestFrame, cancelFrame, now, intervalMs, speed, loop };
  const views = useMemo(
    () => new Map<ToothRef, ToothView>((plan?.teeth ?? []).map((t) => [t.tooth_ref, t])),
    [plan],
  );
  const archOf = useMemo(
    () => new Map<ToothRef, Arch>([...views].map(([ref, tooth]) => [ref, tooth.arch])),
    [views],
  );
  const overview = useMemo(() => stagingOverview(staging, archOf), [staging, archOf]);
  const moving = useMemo(
    () => sortTeeth(overview.teeth, (ref) => chartOrder(views.get(ref))),
    [overview.teeth, views],
  );
  const scale = useMemo(() => stageScale(last), [last]);
  const showAdvanced = advanced && focus === "staging" && count >= 2 && Boolean(onAdvanced);

  // The advanced table shares the rail's stage axis: measure where stage 0 and the target sit.
  useLayoutEffect(() => {
    if (!showAdvanced) return;
    const section = sectionRef.current;
    const measure = () => {
      const rail = railRef.current?.getBoundingClientRect();
      const element = section?.querySelector<HTMLElement>(".s3-adv");
      const drawer = element?.getBoundingClientRect();
      if (!rail || !element || !drawer || rail.width <= 2 * THUMB_HALF_PX) {
        setRailBox(null);
        return;
      }
      // Rows are laid out inside the drawer's border.
      const x = Math.round(rail.left - drawer.left - element.clientLeft + THUMB_HALF_PX);
      const width = Math.round(rail.width - 2 * THUMB_HALF_PX);
      setRailBox((previous) =>
        previous && previous.x === x && previous.width === width ? previous : { x, width },
      );
    };
    measure();
    if (typeof ResizeObserver === "undefined" || !section) {
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }
    const observer = new ResizeObserver(measure);
    observer.observe(section);
    if (railRef.current) observer.observe(railRef.current);
    return () => observer.disconnect();
  }, [showAdvanced, count]);

  useEffect(() => {
    setPlaying(false);
  }, [stagingId]);

  useEffect(() => {
    if (!playing) return;
    const clock = frameRef.current;
    let handle = 0;
    let previous = clock.now();
    const tick = () => {
      const { intervalMs: interval, speed: rate, loop: looping } = frameRef.current;
      const time = clock.now();
      if (time - previous >= interval / rate) {
        previous = time;
        const state = planning.getState();
        const total = state.staging?.stage_count ?? 0;
        if (total < 2) {
          setPlaying(false);
          return;
        }
        if (state.stageIndex >= total - 1) {
          if (!looping) {
            setPlaying(false);
            return;
          }
          planning.setStageIndex(0);
        } else {
          planning.setStageIndex(state.stageIndex + 1);
          if (state.stageIndex + 1 >= total - 1 && !looping) {
            setPlaying(false);
            return;
          }
        }
      }
      handle = clock.requestFrame(tick);
    };
    handle = clock.requestFrame(tick);
    return () => clock.cancelFrame(handle);
  }, [playing, planning]);

  const go = useCallback(
    (index: number) => {
      setPlaying(false);
      planning.setStageIndex(index);
    },
    [planning],
  );

  const togglePlay = useCallback(() => {
    if (playing) {
      setPlaying(false);
      return;
    }
    const state = planning.getState();
    const total = state.staging?.stage_count ?? 0;
    if (total < 2) return;
    if (state.stageIndex >= total - 1) planning.setStageIndex(0);
    setPlaying(true);
  }, [planning, playing]);

  const step = useCallback(
    (key: string): boolean => {
      const index = planning.getState().stageIndex;
      if (key === "ArrowLeft") go(Math.max(index - 1, 0));
      else if (key === "ArrowRight") go(Math.min(index + 1, last));
      else if (key === "Home") go(0);
      else if (key === "End") go(last);
      else return false;
      return true;
    },
    [go, last, planning],
  );

  /** ↑ / ↓ walk the selection through the moving teeth (upper first, chart order). */
  const walkTeeth = useCallback(
    (key: string): boolean => {
      if ((key !== "ArrowUp" && key !== "ArrowDown") || moving.length === 0) return false;
      const current = planning.getState().selection;
      const here = current.length === 1 ? moving.findIndex((t) => t.toothRef === current[0]) : -1;
      const next =
        here < 0
          ? key === "ArrowDown"
            ? 0
            : moving.length - 1
          : (here + (key === "ArrowDown" ? 1 : -1) + moving.length) % moving.length;
      planning.select(moving[next].toothRef, "replace");
      return true;
    },
    [moving, planning],
  );

  // While Staging is open the doctor can drive the stages from anywhere in the workspace.
  // Capture phase: the application's legacy treatment shortcuts also listen on window.
  useEffect(() => {
    if (focus !== "staging" || count < 2) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (ownsKey(event.target, event.key)) return;
      if (event.key === " ") togglePlay();
      else if (!step(event.key) && !walkTeeth(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [focus, count, togglePlay, step, walkTeeth]);

  const classes = `cad-workflow-transport is-local-steps s3-timeline ${className ?? ""}`.trim();
  if (!staging || count === 0) {
    return (
      <section
        className={classes}
        aria-label="Treatment stages"
        data-testid="screen3-timeline"
        data-state="empty"
        data-focus={focus ?? ""}
      >
        <p className="s3-muted">Stages are being prepared.</p>
      </section>
    );
  }

  const current = staging.stages[stageIndex];
  const single = count < 2;
  const fraction = single ? 0 : stageIndex / last;
  const percentAt = (index: number) => Math.round((overview.progress.progress[index] ?? 0) * 100);
  const position = stagePhase(stageIndex, count);
  const indexAt = (clientX: number, rail: HTMLElement): number => {
    const box = rail.getBoundingClientRect();
    const usable = box.width - 2 * THUMB_HALF_PX;
    if (usable <= 0 || single) return 0;
    const ratio = (clientX - box.left - THUMB_HALF_PX) / usable;
    return Math.min(Math.max(Math.round(ratio * last), 0), last);
  };
  const nextSpeed = PLAYBACK_SPEEDS[(PLAYBACK_SPEEDS.indexOf(speed) + 1) % PLAYBACK_SPEEDS.length];
  const selectedMoving = moving.filter((tooth) => selection.includes(tooth.toothRef));
  const focusRange = single ? null : unionRange(selectedMoving);
  const focusTooth = selection.length === 1 ? selectedMoving[0] : undefined;
  const laneFocus = (arch: Arch) =>
    unionRange(selectedMoving.filter((tooth) => tooth.arch === arch));
  const toothLine = single ? null : selectionText(selection, moving, views, stageIndex);

  return (
    <section
      ref={sectionRef}
      className={classes}
      aria-label="Treatment stages"
      data-testid="screen3-timeline"
      data-state={playing ? "playing" : "paused"}
      data-position={position}
      data-focus={focus ?? ""}
      data-lanes={overview.arches.length}
      data-advanced={showAdvanced ? "true" : "false"}
      data-staging-id={staging.staging_id}
      onKeyDown={(event) => {
        if (step(event.key)) event.preventDefault();
      }}
    >
      {showAdvanced && onAdvanced ? (
        <AdvancedStaging
          overview={overview}
          teeth={moving}
          views={views}
          stageIndex={stageIndex}
          last={last}
          selection={selection}
          onSelect={(ref, additive) => planning.select(ref, additive ? "toggle" : "replace")}
          onStage={go}
          onClose={() => onAdvanced(false)}
          onTimingWindow={(toothRef, window) => {
            void planning.timingWindowsEdit([{ tooth_ref: toothRef, timing_window: window }]);
          }}
          onEditTooth={onEditTooth}
          editable={editable}
          mutating={mutating}
          rail={railBox}
        />
      ) : null}
      <div className="s3-timeline-controls" role="group" aria-label="Playback">
        <button
          type="button"
          className="s3-icon"
          onClick={() => go(0)}
          disabled={stageIndex === 0}
          aria-label="First stage (starting position)"
          title="Starting position (Home)"
          data-testid="screen3-timeline-first"
        >
          <Icon name="first" />
        </button>
        <button
          type="button"
          className="s3-icon"
          onClick={() => go(Math.max(stageIndex - 1, 0))}
          disabled={stageIndex === 0}
          aria-label="Previous stage"
          title="Previous stage (←)"
          data-testid="screen3-timeline-prev"
        >
          <Icon name="prev" />
        </button>
        <button
          type="button"
          className="s3-icon s3-play"
          onClick={togglePlay}
          disabled={single}
          aria-label={
            playing ? (demo ? "Pause preview" : "Pause treatment") : demo ? "Play preview" : "Play treatment"
          }
          title={playing ? "Pause (Space)" : "Play from start to target (Space)"}
          aria-pressed={playing}
          data-testid="screen3-timeline-play"
        >
          <Icon name={playing ? "pause" : "play"} />
        </button>
        <button
          type="button"
          className="s3-icon"
          onClick={() => go(Math.min(stageIndex + 1, last))}
          disabled={stageIndex >= last}
          aria-label="Next stage"
          title="Next stage (→)"
          data-testid="screen3-timeline-next"
        >
          <Icon name="next" />
        </button>
        <button
          type="button"
          className="s3-icon"
          onClick={() => go(last)}
          disabled={stageIndex >= last}
          aria-label="Last stage (target)"
          title="Target (End)"
          data-testid="screen3-timeline-last"
        >
          <Icon name="last" />
        </button>
      </div>
      <div className="s3-readout" aria-live="polite">
        <span className="s3-readout-stage">
          <strong data-testid="screen3-timeline-current" data-stage-id={current?.stage_id}>
            {position === "target" && !single ? "Target" : `Stage ${stageIndex}`}
          </strong>
          <small data-testid="screen3-timeline-total">
            {single
              ? "No movement yet"
              : position === "target"
                ? `Stage ${last} of ${last}`
                : `of ${last}`}
          </small>
        </span>
        <span className={`s3-readout-phase is-${position}`} data-testid="screen3-timeline-phase">
          {single
            ? "Starting position"
            : demo
              ? position === "target"
                ? "Visual target"
                : position === "start"
                  ? "Imported segmentation"
                  : `Visual step · ${percentAt(stageIndex)}%`
              : stageMeaning(stageIndex, count, percentAt(stageIndex))}
        </span>
        {toothLine ? (
          <span
            className="s3-readout-tooth"
            data-testid="screen3-timeline-tooth"
            data-state={focusTooth ? toothStageState(focusTooth, stageIndex) : ""}
          >
            {toothLine}
          </span>
        ) : null}
        {!single ? (
          <span className="s3-readout-bar" aria-hidden="true">
            <span style={at(overview.progress.progress[stageIndex] ?? 0)} />
          </span>
        ) : null}
      </div>
      <div className="s3-track" data-single={single ? "true" : "false"}>
        <button
          type="button"
          className={`s3-endpoint is-start ${stageIndex === 0 ? "is-current" : ""}`}
          aria-current={stageIndex === 0 ? "step" : undefined}
          aria-label="Starting position, Stage 0"
          title={
            demo
              ? "Imported segmentation. Not clinically accepted."
              : "Accepted teeth from Verify Teeth"
          }
          data-testid="screen3-timeline-start"
          onClick={() => go(0)}
        >
          <span className="s3-endpoint-mark" aria-hidden="true" />
          <span className="s3-endpoint-text">
            <strong>Start</strong>
            <small>Stage 0</small>
          </span>
        </button>
        {single ? (
          <p className="s3-track-empty" data-testid="screen3-timeline-empty">
            Move teeth in Movement to set the target. The treatment stages appear here.
          </p>
        ) : (
          <>
            <ol className="s3-lane-labels" aria-hidden="true">
              {overview.arches.map((lane) => (
                <li key={lane.arch} data-arch={lane.arch}>
                  {lane.arch === "upper" ? "U" : "L"}
                </li>
              ))}
            </ol>
            <div
              ref={railRef}
              className="s3-rail"
              data-testid="screen3-timeline-rail"
              onPointerMove={(event) => setHoverIndex(indexAt(event.clientX, event.currentTarget))}
              onPointerLeave={() => setHoverIndex(null)}
            >
              {focusRange ? (
                <div
                  className={`s3-rail-focus ${stageIndex >= focusRange.last ? "is-reached" : ""}`}
                  style={span(focusRange.first - 1, focusRange.last, last)}
                  data-testid="screen3-timeline-focus"
                  data-first={focusRange.first}
                  data-last={focusRange.last}
                  data-tooth-ref={focusTooth?.toothRef ?? ""}
                  aria-hidden="true"
                />
              ) : null}
              <ol className="s3-scale" aria-hidden="true">
                {scale.map((k) => (
                  <li key={k} style={at(k / last)} className={k === stageIndex ? "is-current" : ""}>
                    {k}
                  </li>
                ))}
              </ol>
              <div className="s3-rail-line" aria-hidden="true" />
              <div className="s3-rail-fill" style={at(fraction)} aria-hidden="true" />
              <ol className="s3-markers" data-testid="screen3-timeline-stages">
                {staging.stages.map((stage) => {
                  const finding = findingStages?.get(stage.index);
                  const kind =
                    stage.index === 0 ? "start" : stage.index === last ? "target" : "step";
                  const label = `Stage ${stage.index} · ${stageName(stage.index, count)}`;
                  return (
                    <li key={stage.stage_id} style={at(stage.index / last)}>
                      <button
                        type="button"
                        tabIndex={-1}
                        className={[
                          "s3-tick",
                          `is-${kind}`,
                          stage.index === stageIndex ? "is-current" : "",
                          stage.index < stageIndex ? "is-done" : "",
                          finding ? `has-${finding}` : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                        aria-current={stage.index === stageIndex ? "step" : undefined}
                        aria-label={label}
                        title={label}
                        data-stage-id={stage.stage_id}
                        data-finding={finding ?? ""}
                        data-testid={`screen3-timeline-stage-${stage.index}`}
                        onClick={() => go(stage.index)}
                      />
                    </li>
                  );
                })}
              </ol>
              <div className="s3-lanes">
                {overview.arches.map((lane) => (
                  <ArchLane
                    key={lane.arch}
                    lane={lane}
                    last={last}
                    stageIndex={stageIndex}
                    focus={laneFocus(lane.arch)}
                  />
                ))}
              </div>
              <div
                className={`s3-playhead is-${position}`}
                style={at(fraction)}
                data-testid="screen3-timeline-playhead"
                aria-hidden="true"
              >
                <span className="s3-playhead-label">{stageIndex}</span>
              </div>
              {hoverIndex !== null && hoverIndex !== stageIndex ? (
                <div className="s3-rail-hover" style={at(hoverIndex / last)} aria-hidden="true">
                  {hoverIndex === 0
                    ? "Start"
                    : hoverIndex === last
                      ? "Target"
                      : `Stage ${hoverIndex} · ${percentAt(hoverIndex)}%`}
                </div>
              ) : null}
              <input
                className="s3-slider"
                type="range"
                min={0}
                max={last}
                step={1}
                value={stageIndex}
                onChange={(event) => go(Number(event.target.value))}
                aria-label="Treatment stage"
                aria-valuetext={`Stage ${stageIndex} of ${last} · ${stageName(stageIndex, count)}`}
                data-testid="screen3-timeline-slider"
              />
            </div>
          </>
        )}
        <button
          type="button"
          className={`s3-endpoint is-target ${stageIndex === last && !single ? "is-current" : ""}`}
          aria-current={stageIndex === last && !single ? "step" : undefined}
          aria-label={`Target, Stage ${last}`}
          title="Planned final tooth positions"
          disabled={single}
          data-testid="screen3-timeline-target"
          data-editing={focus === "movement" ? "true" : "false"}
          onClick={() => go(last)}
        >
          <span className="s3-endpoint-mark" aria-hidden="true" />
          <span className="s3-endpoint-text">
            <strong>Target</strong>
            <small>{focus === "movement" ? "Editing" : single ? "Not set" : `Stage ${last}`}</small>
          </span>
        </button>
      </div>
      <div className="s3-timeline-options" role="group" aria-label="Playback options">
        {onAdvanced && focus === "staging" ? (
          <button
            type="button"
            className={`s3-option ${showAdvanced ? "is-on" : ""}`}
            disabled={single}
            onClick={() => onAdvanced(!advanced)}
            aria-pressed={showAdvanced}
            aria-label="Advanced staging"
            title="Advanced staging: every moving tooth on the stage axis"
            data-testid="screen3-timeline-advanced"
          >
            <Icon name="rows" />
          </button>
        ) : null}
        <button
          type="button"
          className="s3-option"
          disabled={single}
          onClick={() => setSpeed(nextSpeed)}
          aria-label={`Playback speed ${speed}×`}
          title={`Playback speed (next: ${nextSpeed}×)`}
          data-testid="screen3-timeline-speed"
          data-speed={speed}
        >
          {speed}×
        </button>
        <button
          type="button"
          className={`s3-option ${loop ? "is-on" : ""}`}
          disabled={single}
          onClick={() => setLoop((value) => !value)}
          aria-pressed={loop}
          aria-label="Repeat playback"
          title="Repeat from the start after the target"
          data-testid="screen3-timeline-loop"
        >
          <Icon name="loop" />
        </button>
        {onGhosts ? (
          <button
            type="button"
            className={`s3-option ${ghosts ? "is-on" : ""}`}
            onClick={() => onGhosts(!ghosts)}
            aria-pressed={Boolean(ghosts)}
            aria-label="Show target outline"
            title="Show the target outline over the current stage"
            data-testid="screen3-timeline-ghosts"
          >
            <Icon name="outline" />
          </button>
        ) : null}
      </div>
    </section>
  );
}
