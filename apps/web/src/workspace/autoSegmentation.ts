/**
 * Screen 2 automatic segmentation: state machine + Doctor presenter.
 *
 * Segmentation has one Doctor action, Run Auto Segmentation. Entering the step only reads the
 * persisted result for the current scans (refresh / reopen keeps it); it never starts a run. It
 * never needs or consumes doctor markers. Stages shown are only operations that really run:
 *   - "Separating individual teeth": the per-arch segmentation requests are in flight;
 *   - "Identifying teeth": tooth identity is derived from both segmented arches;
 *   - "Preparing review model": the segmented result is being loaded into the viewport.
 * There is no percentage: the segmentation request reports no measurable progress, so the
 * loader shows an indeterminate track and a ✓ per arch as each arch returns.
 */

import type { CadOperationLoaderRow, CadOperationLoaderView } from "./CadOperationLoader";

export type AutoSegArch = "upper" | "lower";
export type AutoSegArchState = "waiting" | "running" | "done" | "failed";

export type AutoSegPhase =
  /** No current result; Run Auto Segmentation is available. */
  | "idle"
  /** Reading the persisted segmentation for the current scans (refresh / reopen). */
  | "restoring"
  /** Per-arch segmentation requests in flight. */
  | "segmenting"
  /** Both arches segmented; tooth identity is being derived. */
  | "identifying"
  /** Result accepted; the segmented model is loading into the viewport. */
  | "preparing_review"
  /** Shown briefly after a live run once the model is on screen. */
  | "complete"
  /** Segmented model on screen; Next is available. */
  | "ready"
  /** Segmentation (or identity) did not complete; the prepared scan stays visible. */
  | "failed";

export type AutoSegFailure = "segmentation" | "identity" | "unavailable";

export interface AutoSegState {
  phase: AutoSegPhase;
  /** Scan identity the phase belongs to (upload + preparation version per arch). */
  key: string | null;
  arches: Record<AutoSegArch, AutoSegArchState>;
  /** True when the result came from the persisted record (no completion flash). */
  restored: boolean;
  failure: AutoSegFailure | null;
  /** False when repeating the request cannot separate the teeth. */
  retryable: boolean;
  /** Per-arch clinical sentence. Null when that arch succeeded. */
  reasons: Partial<Record<AutoSegArch, string | null>>;
}

export type AutoSegAction =
  | { type: "restore"; key: string }
  | { type: "restore_none" }
  | { type: "start"; key: string; pending?: readonly AutoSegArch[] }
  | { type: "arch"; arch: AutoSegArch; ok: boolean }
  | { type: "identifying" }
  | { type: "accepted"; restored: boolean }
  | { type: "displayed" }
  | { type: "settled" }
  | {
      type: "fail";
      failure?: AutoSegFailure;
      retryable?: boolean;
      reasons?: Partial<Record<AutoSegArch, string | null>>;
    }
  | { type: "reset" };

const WAITING: Record<AutoSegArch, AutoSegArchState> = { upper: "waiting", lower: "waiting" };

export const INITIAL_AUTO_SEG_STATE: AutoSegState = {
  phase: "idle",
  key: null,
  arches: WAITING,
  restored: false,
  failure: null,
  retryable: true,
  reasons: {},
};

export function autoSegReducer(state: AutoSegState, action: AutoSegAction): AutoSegState {
  switch (action.type) {
    case "restore":
      return {
        phase: "restoring",
        key: action.key,
        arches: WAITING,
        restored: true,
        failure: null,
        retryable: true,
        reasons: {},
      };
    case "restore_none":
      return state.phase === "restoring" ? { ...state, phase: "idle", restored: false } : state;
    case "start": {
      const pending = action.pending;
      const nextArch = (arch: AutoSegArch): AutoSegArchState => {
        if (!pending) return "running";
        if (pending.includes(arch)) return "running";
        return state.arches[arch] === "done" ? "done" : "running";
      };
      return {
        phase: "segmenting",
        key: action.key,
        arches: { upper: nextArch("upper"), lower: nextArch("lower") },
        restored: false,
        failure: null,
        retryable: true,
        reasons: {},
      };
    }
    case "arch":
      if (state.phase !== "segmenting") return state;
      return {
        ...state,
        arches: { ...state.arches, [action.arch]: action.ok ? "done" : "failed" },
      };
    case "identifying":
      if (state.phase !== "segmenting" && state.phase !== "restoring") return state;
      return { ...state, phase: "identifying", arches: { upper: "done", lower: "done" } };
    case "accepted":
      if (
        state.phase !== "segmenting" &&
        state.phase !== "restoring" &&
        state.phase !== "identifying"
      ) {
        return state;
      }
      return {
        ...state,
        phase: "preparing_review",
        arches: { upper: "done", lower: "done" },
        restored: action.restored,
      };
    case "displayed":
      if (state.phase !== "preparing_review") return state;
      return { ...state, phase: state.restored ? "ready" : "complete" };
    case "settled":
      return state.phase === "complete" ? { ...state, phase: "ready" } : state;
    case "fail": {
      const failure = action.failure ?? "segmentation";
      return {
        ...state,
        phase: "failed",
        failure,
        retryable: action.retryable ?? failure !== "unavailable",
        reasons: action.reasons ?? state.reasons,
        arches: {
          upper: state.arches.upper === "done" ? "done" : "failed",
          lower: state.arches.lower === "done" ? "done" : "failed",
        },
      };
    }
    case "reset":
      return INITIAL_AUTO_SEG_STATE;
    default:
      return state;
  }
}

export const AUTO_SEG_COPY = {
  title: "Automatically Segment Teeth",
  run: "Run Auto Segmentation",
  separating: "Separating individual teeth",
  identifying: "Identifying teeth",
  reviewModel: "Preparing review model",
  complete: "Segmentation Complete",
  failed: "Segmentation could not be completed",
  failedDetail: "The prepared scans are unchanged. Try again to segment the teeth.",
  unavailable: "Tooth segmentation is not available",
  unavailableDetail:
    "The prepared scans were not changed. Trying again will not separate the teeth on this computer.",
  archSegmented: "segmented",
  archNotSegmented: "not segmented",
  identityFailed: "Teeth could not be identified",
  identityFailedDetail:
    "The segmented teeth are unchanged. Try again to segment and identify the teeth.",
  retry: "Try again",
  ready: "Segmentation is ready. Continue to Screen 3.",
  waiting: "Run Auto Segmentation to separate the teeth of both prepared scans.",
  automatic: "Segmentation is running automatically.",
  arch: (arch: AutoSegArch) => (arch === "upper" ? "Upper Teeth" : "Lower Teeth"),
} as const;

export interface AutoSegmentationView extends CadOperationLoaderView {
  phase: AutoSegPhase;
  /** Segmentation is complete and may continue directly to Screen 3. */
  canContinue: boolean;
  /** Any automatic work in flight (locks step navigation). */
  busy: boolean;
  /** Run Auto Segmentation is available (no current result and nothing in flight). */
  canRun: boolean;
}

function rowText(state: AutoSegState, arch: AutoSegArch): string {
  const name = AUTO_SEG_COPY.arch(arch);
  if (state.phase !== "failed") return name;
  if (state.arches[arch] === "done") return `${name} · ${AUTO_SEG_COPY.archSegmented}`;
  return `${name} · ${AUTO_SEG_COPY.archNotSegmented}`;
}

function rows(state: AutoSegState): CadOperationLoaderRow[] {
  return (["upper", "lower"] as const).map((arch) => ({
    id: arch,
    state: state.arches[arch],
    text: rowText(state, arch),
  }));
}

function failureDetail(state: AutoSegState): string {
  const sentences = (["upper", "lower"] as const)
    .filter((arch) => state.arches[arch] === "failed")
    .map((arch) => state.reasons[arch])
    .filter((reason): reason is string => Boolean(reason));
  const unique = [...new Set(sentences)];
  if (unique.length === 0) {
    return state.failure === "unavailable"
      ? AUTO_SEG_COPY.unavailableDetail
      : AUTO_SEG_COPY.failedDetail;
  }
  const kept = (["upper", "lower"] as const).filter((arch) => state.arches[arch] === "done");
  const keptSentence =
    kept.length === 1
      ? `${AUTO_SEG_COPY.arch(kept[0])} stayed segmented and will not be run again.`
      : "";
  return [unique.join(" "), keptSentence].filter(Boolean).join(" ");
}

export function presentAutoSegmentation(state: AutoSegState): AutoSegmentationView {
  const base = {
    phase: state.phase,
    title: AUTO_SEG_COPY.title,
    progress: null,
    technicalDetail: null,
    stage: state.phase,
    rows: rows(state),
  };
  const working = {
    visible: true,
    headline: null,
    indeterminate: true,
    complete: false,
    failed: false,
    detail: null,
    canRetry: false,
    canContinue: false,
    busy: true,
    canRun: false,
  };
  switch (state.phase) {
    case "segmenting":
      return { ...base, ...working, statusLine: AUTO_SEG_COPY.separating };
    case "identifying":
      return { ...base, ...working, statusLine: AUTO_SEG_COPY.identifying };
    case "preparing_review":
      return { ...base, ...working, statusLine: AUTO_SEG_COPY.reviewModel };
    case "restoring":
      // Reading a saved result is not a Doctor-started operation: no loader, controls wait.
      return { ...base, ...working, visible: false, statusLine: null };
    case "complete":
      return {
        ...base,
        visible: true,
        headline: AUTO_SEG_COPY.complete,
        statusLine: null,
        progress: 1,
        indeterminate: false,
        complete: true,
        failed: false,
        detail: null,
        canRetry: false,
        canContinue: true,
        busy: false,
        canRun: false,
      };
    case "failed": {
      const identity = state.failure === "identity";
      const unavailable = state.failure === "unavailable";
      const retryable = state.retryable && !unavailable;
      return {
        ...base,
        visible: true,
        headline: identity
          ? AUTO_SEG_COPY.identityFailed
          : unavailable
            ? AUTO_SEG_COPY.unavailable
            : AUTO_SEG_COPY.failed,
        statusLine: null,
        indeterminate: false,
        complete: false,
        failed: true,
        detail: identity ? AUTO_SEG_COPY.identityFailedDetail : failureDetail(state),
        canRetry: identity || retryable,
        canContinue: false,
        busy: false,
        canRun: identity || retryable,
      };
    }
    case "ready":
      return {
        ...base,
        visible: false,
        headline: null,
        statusLine: null,
        indeterminate: false,
        complete: true,
        failed: false,
        detail: null,
        canRetry: false,
        canContinue: true,
        busy: false,
        canRun: false,
      };
    case "idle":
    default:
      return {
        ...base,
        visible: false,
        headline: null,
        statusLine: null,
        indeterminate: false,
        complete: false,
        failed: false,
        detail: null,
        canRetry: false,
        canContinue: false,
        busy: false,
        canRun: true,
      };
  }
}

/** Scan identity segmentation results are bound to (upload + accepted preparation per arch). */
export function segmentationSourceKey(input: {
  caseId: string | null | undefined;
  upper: { sha256?: string | null; preparedSha256?: string | null } | null | undefined;
  lower: { sha256?: string | null; preparedSha256?: string | null } | null | undefined;
}): string | null {
  if (!input.caseId || !input.upper?.sha256 || !input.lower?.sha256) return null;
  const part = (entry: { sha256?: string | null; preparedSha256?: string | null }) =>
    `${entry.sha256}+${entry.preparedSha256 ?? "-"}`;
  return `${input.caseId}|${part(input.upper)}|${part(input.lower)}`;
}

/**
 * Automation submits segmentation once the step is open and the saved run for these scans is
 * absent. A restored result, a failure, and Manual do not submit.
 */
export function shouldAutoStartSegmentation(input: {
  mode: "manual" | "automatic";
  active: boolean;
  phase: string;
  /** Phase key. Idle before the saved-run read has a null key and must not submit. */
  stateKey: string | null;
  sourceKey: string | null;
  hasCurrentResult: boolean;
  alreadyStartedKey: string | null;
}): boolean {
  return (
    input.mode === "automatic" &&
    input.active &&
    Boolean(input.sourceKey) &&
    input.stateKey === input.sourceKey &&
    input.phase === "idle" &&
    !input.hasCurrentResult &&
    input.alreadyStartedKey !== input.sourceKey
  );
}

/**
 * What entering Segmentation should do. A current result does nothing. Otherwise read the
 * persisted record. Manual segmentation still starts only from Run.
 */
export function autoSegEntryAction(input: {
  state: AutoSegState;
  key: string | null;
  hasCurrentResult: boolean;
}): "none" | "restore" {
  if (!input.key) return "none";
  if (input.hasCurrentResult) return "none";
  if (input.state.key === input.key) {
    // A "ready" phase without a loaded result means the result was cleared: look again.
    const settledWithoutResult = input.state.phase === "ready" || input.state.phase === "complete";
    if (!settledWithoutResult) return "none";
  }
  return "restore";
}
