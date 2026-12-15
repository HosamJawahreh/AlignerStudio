/**
 * Doctor-facing reading of the head staging document (presentation only).
 *
 * Everything here is derived from the server's deterministic stages: the per-tooth
 * interpolation factors and the pose vectors `[w, x, y, z, tx, ty, tz]` in S. Nothing is
 * stored, sent or used as authority; the staging engine stays the only source of stages.
 * A tooth "moves in stage k" when its factor grows from stage k-1 to stage k. Required
 * stages, limits and timing are read as the server reported them; clinical per-tooth
 * timing is not authored by the domain yet, so nothing here proposes or fakes it.
 */

import type { Arch, PoseVector, StageDocument, StagingDocument, ToothRef } from "./types";

const EPSILON = 1e-9;

export interface StagingProgress {
  /** Mean planned-movement fraction (0…1) of the moving teeth, per stage index. */
  progress: number[];
  /** Teeth whose target differs from the starting position. */
  plannedTeeth: number;
}

export interface ArchStaging {
  arch: Arch;
  /** Teeth of this arch that move at all. */
  movingTeeth: number;
  /** Per stage index: true when at least one tooth of the arch moves into that stage. */
  active: boolean[];
  /** First and last stage in which the arch moves; null when it does not move. */
  first: number | null;
  last: number | null;
}

export interface ToothStaging {
  toothRef: ToothRef;
  arch: Arch;
  /** Factor (0…1) of the tooth's planned movement reached at each stage index. */
  factors: number[];
  first: number | null;
  last: number | null;
  /** Straight-line translation and rotation angle from the start to the target. */
  targetTranslationMm: number;
  targetRotationDeg: number;
  /** Moving stages the engine needs for this tooth under its per-stage limits. */
  requiredStages: number | null;
  /** Largest translation and rotation added between two consecutive stages. */
  stepTranslationMm: number;
  stepRotationDeg: number;
  /** This tooth needs every stage: it sets the length of the treatment. */
  setsLength: boolean;
}

/** How the server schedules the teeth, including any authored per-tooth stage windows. */
export interface StagingTiming {
  mode: string | null;
  status: string | null;
  /** Per-tooth stage windows the server applied (none while timing is synchronous). */
  windows: number;
  /** Clinical timing still requires review (the server's `status`). */
  pending: boolean;
}

/** Per-stage limits the engine staged with (engineering defaults, not clinical limits). */
export interface StagingLimits {
  translationMm: number | null;
  rotationDeg: number | null;
  clinical: boolean;
}

export interface StagingOverview {
  progress: StagingProgress;
  arches: ArchStaging[];
  teeth: ToothStaging[];
  /** Teeth in the staging that do not move, per arch. */
  still: Record<Arch, ToothRef[]>;
  timing: StagingTiming;
  limits: StagingLimits;
}

export type ToothStageState = "not-started" | "moving" | "reached";

function archOfRef(toothRef: ToothRef, archOf?: ReadonlyMap<ToothRef, Arch>): Arch {
  const known = archOf?.get(toothRef);
  if (known) return known;
  return toothRef.startsWith("lower") ? "lower" : "upper";
}

export function translationMm(pose: PoseVector | undefined): number {
  if (!pose) return 0;
  return Math.hypot(pose[4], pose[5], pose[6]);
}

export function rotationDeg(pose: PoseVector | undefined): number {
  if (!pose) return 0;
  const w = Math.min(1, Math.abs(pose[0]));
  return (2 * Math.acos(w) * 180) / Math.PI;
}

/** Translation and rotation angle between two poses of the same tooth. */
function stepBetween(a: PoseVector | undefined, b: PoseVector | undefined): [number, number] {
  if (!a || !b) return [0, 0];
  const translation = Math.hypot(b[4] - a[4], b[5] - a[5], b[6] - a[6]);
  const dot = Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]));
  return [translation, (2 * Math.acos(dot) * 180) / Math.PI];
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function readTiming(staging: StagingDocument | null): StagingTiming {
  const timing = staging?.timing ?? {};
  const windows = timing.windows;
  const status = typeof timing.status === "string" ? timing.status : null;
  return {
    mode: typeof timing.mode === "string" ? timing.mode : null,
    status,
    windows: windows && typeof windows === "object" ? Object.keys(windows).length : 0,
    pending: status === null || status === "requires_review",
  };
}

function readLimits(staging: StagingDocument | null): StagingLimits {
  const limits = staging?.limits ?? {};
  return {
    translationMm: numberOrNull(limits.translation_mm),
    rotationDeg: numberOrNull(limits.rotation_deg),
    clinical: limits.clinical_limit === true,
  };
}

/**
 * Factor of `slot` at `stage`: the server's factor, or (when a document carries no
 * factors) the share of the target translation, else rotation, that the pose has reached.
 */
function factorAt(stage: StageDocument, slot: number, target: StageDocument): number {
  const given = stage.factors[slot];
  if (given !== undefined) return given;
  const total = translationMm(target.poses[slot]);
  if (total > EPSILON) return Math.min(1, translationMm(stage.poses[slot]) / total);
  const angle = rotationDeg(target.poses[slot]);
  return angle > EPSILON ? Math.min(1, rotationDeg(stage.poses[slot]) / angle) : 0;
}

function movingRange(factors: readonly number[]): { first: number | null; last: number | null } {
  let first: number | null = null;
  let last: number | null = null;
  for (let k = 1; k < factors.length; k += 1) {
    if (factors[k] - factors[k - 1] > EPSILON) {
      first ??= k;
      last = k;
    }
  }
  return { first, last };
}

export function stagingProgress(staging: StagingDocument | null): StagingProgress {
  if (!staging || staging.stages.length === 0) return { progress: [], plannedTeeth: 0 };
  const target = staging.stages[staging.stages.length - 1];
  const moving = staging.tooth_order
    .map((_, slot) => (factorAt(target, slot, target) > EPSILON ? slot : -1))
    .filter((slot) => slot >= 0);
  const progress = staging.stages.map((stage) => {
    if (moving.length === 0) return 0;
    let sum = 0;
    for (const slot of moving) sum += factorAt(stage, slot, target);
    return sum / moving.length;
  });
  return { progress, plannedTeeth: moving.length };
}

export function stagingOverview(
  staging: StagingDocument | null,
  archOf?: ReadonlyMap<ToothRef, Arch>,
): StagingOverview {
  const progress = stagingProgress(staging);
  const timing = readTiming(staging);
  const limits = readLimits(staging);
  const still: Record<Arch, ToothRef[]> = { upper: [], lower: [] };
  if (!staging || staging.stages.length === 0) {
    return { progress, arches: [], teeth: [], still, timing, limits };
  }
  const count = staging.stages.length;
  const target = staging.stages[count - 1];
  const teeth: ToothStaging[] = [];
  staging.tooth_order.forEach((toothRef, slot) => {
    const arch = archOfRef(toothRef, archOf);
    const factors = staging.stages.map((stage) => factorAt(stage, slot, target));
    if ((factors[count - 1] ?? 0) <= EPSILON) {
      still[arch].push(toothRef);
      return;
    }
    const { first, last } = movingRange(factors);
    let stepTranslationMm = 0;
    let stepRotationDeg = 0;
    for (let k = 1; k < count; k += 1) {
      const [translation, rotation] = stepBetween(
        staging.stages[k - 1].poses[slot],
        staging.stages[k].poses[slot],
      );
      stepTranslationMm = Math.max(stepTranslationMm, translation);
      stepRotationDeg = Math.max(stepRotationDeg, rotation);
    }
    const required = numberOrNull(staging.required_stages?.[toothRef]);
    teeth.push({
      toothRef,
      arch,
      factors,
      first,
      last,
      targetTranslationMm: translationMm(target.poses[slot]),
      targetRotationDeg: rotationDeg(target.poses[slot]),
      requiredStages: required,
      stepTranslationMm,
      stepRotationDeg,
      setsLength: required !== null && required > 0 && required >= count - 1,
    });
  });
  const present = new Set<Arch>(staging.tooth_order.map((ref) => archOfRef(ref, archOf)));
  const arches = (["upper", "lower"] as const)
    .filter((arch) => present.has(arch))
    .map((arch): ArchStaging => {
      const own = teeth.filter((tooth) => tooth.arch === arch);
      const active = staging.stages.map(
        (_, k) => k > 0 && own.some((tooth) => tooth.factors[k] - tooth.factors[k - 1] > EPSILON),
      );
      const first = active.indexOf(true);
      const last = active.lastIndexOf(true);
      return {
        arch,
        movingTeeth: own.length,
        active,
        first: first >= 0 ? first : null,
        last: last >= 0 ? last : null,
      };
    });
  return { progress, arches, teeth, still, timing, limits };
}

/** Where a moving tooth is at `index`: not started yet, between its stages, or at its target. */
export function toothStageState(tooth: ToothStaging, index: number): ToothStageState {
  if (tooth.first === null || tooth.last === null) return "reached";
  if (index < tooth.first) return "not-started";
  return index >= tooth.last ? "reached" : "moving";
}

/** Teeth whose position changes from stage `index - 1` to stage `index`. */
export function teethMovingInto(teeth: readonly ToothStaging[], index: number): ToothStaging[] {
  if (index <= 0) return [];
  return teeth.filter(
    (tooth) => (tooth.factors[index] ?? 0) - (tooth.factors[index - 1] ?? 0) > EPSILON,
  );
}

/** Smallest window covering the moving range of every given tooth. */
export function unionRange(teeth: readonly ToothStaging[]): { first: number; last: number } | null {
  let first = Infinity;
  let last = -Infinity;
  for (const tooth of teeth) {
    if (tooth.first === null || tooth.last === null) continue;
    first = Math.min(first, tooth.first);
    last = Math.max(last, tooth.last);
  }
  return Number.isFinite(first) ? { first, last } : null;
}

/** Upper arch first, then chart order (`rank`), then reference. */
export function sortTeeth<T extends { arch: Arch; toothRef: ToothRef }>(
  teeth: readonly T[],
  rank: (toothRef: ToothRef) => number,
): T[] {
  return [...teeth].sort((a, b) => {
    if (a.arch !== b.arch) return a.arch === "upper" ? -1 : 1;
    return rank(a.toothRef) - rank(b.toothRef) || a.toothRef.localeCompare(b.toothRef);
  });
}

/** Stage numbers printed under the timeline: every stage when few, else a round step. */
export function stageScale(last: number): number[] {
  if (last <= 0) return [0];
  const step = last <= 12 ? 1 : last <= 30 ? 5 : last <= 60 ? 10 : 20;
  const marks: number[] = [];
  for (let k = 0; k < last; k += step) marks.push(k);
  if (step > 1 && last - marks[marks.length - 1] < step / 2) marks.pop();
  marks.push(last);
  return marks;
}

export function stagePhase(index: number, count: number): "start" | "progress" | "target" {
  if (index <= 0) return "start";
  return index >= count - 1 ? "target" : "progress";
}

/** "Stages 3–9", "Stage 4" or null for a range that does not exist. */
export function stageRangeLabel(first: number | null, last: number | null): string | null {
  if (first === null || last === null) return null;
  return first === last ? `Stage ${first}` : `Stages ${first}–${last}`;
}
