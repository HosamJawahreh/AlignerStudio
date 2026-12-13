/**
 * What the validation indicators may show for the head version (blueprint §7.9, §9.9).
 *
 * - A result is CURRENT only if it belongs to the head session, the head version and the
 *   head staging, and its findings carry exactly the head staging's stage IDs. Anything
 *   else is STALE or a MISMATCH and its findings are never exposed as current.
 * - Findings are the unchanged `GeometricValidationEngine` output (pairs, measured values,
 *   per-stage status) with its engineering thresholds; no threshold is added here.
 * - Stage 0 is the accepted source geometry (identity poses). A pair found at Stage 0 is a
 *   source-geometry finding; at later stages a pair is either also present at Stage 0 or
 *   new with the movement/staging.
 */

import type {
  SessionSummary,
  StagingDocument,
  ToothRef,
  ValidationDocument,
  ValidationJobError,
  ValidationPair,
  ValidationState,
} from "./types";

export type ValidationDisplayState =
  "none" | "pending" | "running" | "loading" | "current" | "stale" | "error" | "mismatch";

export type FindingKind = "collision" | "contact" | "proximity";
export type FindingOrigin = "source" | "also_at_stage0" | "new";

export interface FindingView {
  kind: FindingKind;
  toothA: ToothRef;
  toothB: ToothRef;
  /** The validator's measured depth (collision) or distance (contact, proximity), mm. */
  value: number | null;
  origin: FindingOrigin;
  /** The same pair's measured value at Stage 0, when present there. */
  stage0Value: number | null;
}

export interface StageFindingsView {
  stageId: string;
  index: number;
  isSource: boolean;
  /** The validator's own stage status, verbatim. */
  status: string | null;
  pairsEvaluated: number | null;
  findings: FindingView[];
  newCount: number;
  stage0Count: number;
  errors: string[];
}

export interface ValidationView {
  state: ValidationDisplayState;
  reason: string | null;
  jobState: string | null;
  /** Identity of the result being described (not of the head). */
  stagingId: string | null;
  versionId: string | null;
  headStagingId: string | null;
  headVersionId: string | null;
  stageCount: number | null;
  stages: StageFindingsView[];
  error: ValidationJobError | null;
  thresholds: ValidationDocument["thresholds_mm"] | null;
  slow: boolean | null;
  runtimeMs: number | null;
}

export interface ValidationInputs {
  session: SessionSummary | null;
  staging: StagingDocument | null;
  validation: ValidationState | ValidationDocument | null;
}

const KINDS: [FindingKind, "collisions" | "contacts" | "proximity_warnings"][] = [
  ["collision", "collisions"],
  ["contact", "contacts"],
  ["proximity", "proximity_warnings"],
];

function pairKey(kind: FindingKind, pair: ValidationPair): string {
  const [a, b] = [pair.tooth_a, pair.tooth_b].sort();
  return `${kind}|${a}|${b}`;
}

function measured(kind: FindingKind, pair: ValidationPair): number | null {
  const value = kind === "collision" ? pair.measured_depth : pair.measured_distance;
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function isDocument(value: ValidationState | ValidationDocument): value is ValidationDocument {
  return "findings_by_stage" in value;
}

function base(inputs: ValidationInputs, doc: ValidationState | null): ValidationView {
  return {
    state: "none",
    reason: null,
    jobState: doc?.job_state ?? doc?.state ?? null,
    stagingId: doc?.staging_id ?? null,
    versionId: doc?.version_id ?? null,
    headStagingId: inputs.staging?.staging_id ?? null,
    headVersionId: inputs.staging?.version_id ?? null,
    stageCount: doc?.stage_count ?? null,
    stages: [],
    error: null,
    thresholds: doc && isDocument(doc) ? (doc.thresholds_mm ?? null) : null,
    slow: doc?.slow ?? null,
    runtimeMs: doc?.runtime_ms ?? null,
  };
}

/** Per-stage findings with their Stage-0 origin; stage IDs must already be verified. */
export function classifyFindings(doc: ValidationDocument): StageFindingsView[] {
  const stages = doc.findings_by_stage ?? [];
  const source = new Map<string, number | null>();
  for (const [kind, field] of KINDS) {
    for (const pair of stages[0]?.[field] ?? [])
      source.set(pairKey(kind, pair), measured(kind, pair));
  }
  return stages.map((stage, position) => {
    const index = stage.stage_index ?? position;
    const isSource = index === 0;
    const findings: FindingView[] = [];
    for (const [kind, field] of KINDS) {
      for (const pair of stage[field] ?? []) {
        const key = pairKey(kind, pair);
        findings.push({
          kind,
          toothA: pair.tooth_a,
          toothB: pair.tooth_b,
          value: measured(kind, pair),
          origin: isSource ? "source" : source.has(key) ? "also_at_stage0" : "new",
          stage0Value: source.has(key) ? (source.get(key) ?? null) : null,
        });
      }
    }
    return {
      stageId: stage.stage_id,
      index,
      isSource,
      status: stage.status ?? null,
      pairsEvaluated: stage.pairs_evaluated ?? null,
      findings,
      newCount: findings.filter((item) => item.origin === "new").length,
      stage0Count: findings.filter((item) => item.origin !== "new").length,
      errors: stage.errors ?? [],
    };
  });
}

export function validationView(inputs: ValidationInputs): ValidationView {
  const { session, staging, validation: doc } = inputs;
  const view = base(inputs, doc);
  if (!staging || !doc) return { ...view, reason: doc ? "no_staging" : "not_run" };
  if (doc.session_id && session?.session_id && doc.session_id !== session.session_id) {
    return { ...view, state: "mismatch", reason: "session_mismatch" };
  }
  if (doc.staging_id !== staging.staging_id) {
    return { ...view, state: "stale", reason: "staging_changed" };
  }
  if (doc.version_id && doc.version_id !== staging.version_id) {
    return { ...view, state: "mismatch", reason: "version_mismatch" };
  }
  if (session && session.status !== "ACTIVE") {
    return { ...view, state: "stale", reason: "source_changed" };
  }
  if (doc.state === "STALE" || doc.current === false) {
    return { ...view, state: "stale", reason: "staging_changed" };
  }
  switch (doc.state) {
    case "PENDING":
      return { ...view, state: "pending" };
    case "RUNNING":
      return { ...view, state: "running" };
    case "FAILED":
      return {
        ...view,
        state: "error",
        reason: doc.error?.code ?? "validation_failed",
        error: doc.error ?? null,
      };
    case "COMPLETE": {
      if (!isDocument(doc) || !doc.findings_by_stage) return { ...view, state: "loading" };
      const expected = staging.stages.map((stage) => stage.stage_id);
      const actual = doc.findings_by_stage.map((stage) => stage.stage_id);
      if (actual.length !== expected.length || actual.some((id, i) => id !== expected[i])) {
        return { ...view, state: "mismatch", reason: "stage_ids_mismatch" };
      }
      return { ...view, state: "current", stages: classifyFindings(doc) };
    }
    default:
      return { ...view, reason: "not_run" };
  }
}

export type TintKind = "collision" | "contact";
export interface ToothTint {
  kind: TintKind;
  /** "plan": new with the movement/staging; "source": already in the accepted geometry. */
  origin: "plan" | "source";
}

function tintRank(tint: ToothTint): number {
  return (tint.kind === "collision" ? 2 : 0) + (tint.origin === "plan" ? 1 : 0);
}

/**
 * Viewport tints for one stage of a CURRENT result: collision outranks contact and
 * plan-generated outranks source findings. Proximity warnings are not tinted. Any
 * non-current result yields no tints, so a stale result is never painted on the teeth.
 */
export function stageTints(view: ValidationView, stageIndex: number): Map<ToothRef, ToothTint> {
  const tints = new Map<ToothRef, ToothTint>();
  if (view.state !== "current") return tints;
  const stage = view.stages.find((item) => item.index === stageIndex);
  for (const item of stage?.findings ?? []) {
    if (item.kind === "proximity") continue;
    const tint: ToothTint = { kind: item.kind, origin: item.origin === "new" ? "plan" : "source" };
    for (const ref of [item.toothA, item.toothB]) {
      const previous = tints.get(ref);
      if (!previous || tintRank(tint) > tintRank(previous)) tints.set(ref, tint);
    }
  }
  return tints;
}

/** Stages of a CURRENT result with a plan-generated collision or contact. */
export function planFindingStages(view: ValidationView): Map<number, TintKind> {
  const marks = new Map<number, TintKind>();
  if (view.state !== "current") return marks;
  for (const stage of view.stages) {
    const fresh = stage.findings.filter((item) => item.origin === "new");
    if (fresh.some((item) => item.kind === "collision")) marks.set(stage.index, "collision");
    else if (fresh.some((item) => item.kind === "contact")) marks.set(stage.index, "contact");
  }
  return marks;
}
