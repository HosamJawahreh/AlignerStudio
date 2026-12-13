/**
 * Drives automatic segmentation for the Segmentation step.
 *
 * Entering Segmentation with no current result only reads the persisted run for the current scans
 * (refresh / reopen keeps the result). Manual mode starts segmentation from Run or Try again.
 * Automation submits once after that read finds nothing. The app supplies the real operations;
 * this hook owns ordering, stale-result guards and the loader state. Nothing here invents teeth.
 */

import { useCallback, useEffect, useReducer, useRef } from "react";
import {
  INITIAL_AUTO_SEG_STATE,
  autoSegEntryAction,
  autoSegReducer,
  presentAutoSegmentation,
  shouldAutoStartSegmentation,
  type AutoSegArch,
  type AutoSegFailure,
  type AutoSegmentationView,
  type AutoSegState,
} from "./autoSegmentation";

export interface AutoSegEvents {
  /** One arch's segmentation request returned (ok = it produced teeth). */
  arch: (arch: AutoSegArch, ok: boolean) => void;
  /** Both arches segmented; tooth identity derivation started. */
  identifying: () => void;
  /** The result was accepted and is now loading into the viewport. */
  accepted: () => void;
}

/** `true` = applied. A failure object carries the clinical reason and whether retry can help. */
export type AutoSegOutcome =
  | boolean
  | AutoSegFailure
  | {
      ok: false;
      failure: AutoSegFailure;
      retryable: boolean;
      reasons?: Partial<Record<AutoSegArch, string | null>>;
    };

export interface UseAutoSegmentationInput {
  /** Doctor is on the Segmentation step with both scans ready. */
  active: boolean;
  /** Current scan identity; results bound to another key are stale. */
  sourceKey: string | null;
  /** A complete result (segmentation + identity) for `sourceKey` is already loaded in the app. */
  hasCurrentResult: boolean;
  /** The segmented model is on screen (or its context could not load). */
  displayed: boolean;
  /** Automation submits once when the saved run for these scans is absent. Manual never does. */
  automatic?: boolean;
  /** Load the persisted run for `key`; true when a ready result was applied. */
  restore: (key: string, events: AutoSegEvents) => Promise<AutoSegOutcome>;
  /**
   * Segment `arches`, or both when omitted.
   * True when real teeth and identity were produced and applied.
   */
  segment: (
    key: string,
    events: AutoSegEvents,
    arches?: readonly AutoSegArch[],
  ) => Promise<AutoSegOutcome>;
}

export const AUTO_SEG_COMPLETION_MS = 2600;
export const AUTO_SEG_AUTOMATIC_COMPLETION_MS = 450;
/** Remembers a submitted segmentation so refresh does not submit it again. */
const AUTO_SEG_STARTED_KEY = "alignerstudio.auto-segmentation-started";

function rememberedSegmentationStart(sourceKey: string | null): string | null {
  if (!sourceKey) return null;
  try {
    return sessionStorage.getItem(AUTO_SEG_STARTED_KEY) === sourceKey ? sourceKey : null;
  } catch {
    return null;
  }
}

function rememberSegmentationStart(sourceKey: string): void {
  try {
    sessionStorage.setItem(AUTO_SEG_STARTED_KEY, sourceKey);
  } catch {
    /* storage unavailable */
  }
}
/** Safety net only: the review context always settles once its scan bases have loaded. */
export const AUTO_SEG_DISPLAY_TIMEOUT_MS = 180000;

export function useAutoSegmentation(input: UseAutoSegmentationInput): {
  state: AutoSegState;
  view: AutoSegmentationView;
  run: () => void;
  retry: () => void;
} {
  const [state, dispatch] = useReducer(autoSegReducer, INITIAL_AUTO_SEG_STATE);
  const keyRef = useRef(input.sourceKey);
  keyRef.current = input.sourceKey;
  const opsRef = useRef({ restore: input.restore, segment: input.segment });
  opsRef.current = { restore: input.restore, segment: input.segment };
  const runIdRef = useRef(0);
  const stateRef = useRef(state);
  stateRef.current = state;
  const startedForRef = useRef<string | null>(null);

  const runSegment = useCallback((key: string, arches?: readonly AutoSegArch[]) => {
    const runId = ++runIdRef.current;
    const live = () => runIdRef.current === runId;
    dispatch({ type: "start", key, pending: arches });
    const events: AutoSegEvents = {
      arch: (arch, ok) => {
        if (live()) dispatch({ type: "arch", arch, ok });
      },
      identifying: () => {
        if (live()) dispatch({ type: "identifying" });
      },
      accepted: () => {
        if (live()) dispatch({ type: "accepted", restored: false });
      },
    };
    void opsRef.current
      .segment(key, events, arches)
      .catch((): AutoSegOutcome => false)
      .then((outcome) => {
        if (!live() || keyRef.current !== key) return;
        if (outcome === true) return;
        if (typeof outcome === "object" && outcome) {
          dispatch({
            type: "fail",
            failure: outcome.failure,
            retryable: outcome.retryable,
            reasons: outcome.reasons,
          });
          return;
        }
        dispatch({
          type: "fail",
          failure:
            outcome === "identity"
              ? "identity"
              : outcome === "unavailable"
                ? "unavailable"
                : "segmentation",
        });
      });
  }, []);

  const runEntry = useCallback((key: string) => {
    const runId = ++runIdRef.current;
    const live = () => runIdRef.current === runId;
    dispatch({ type: "restore", key });
    const events: AutoSegEvents = {
      arch: () => undefined,
      identifying: () => undefined,
      accepted: () => {
        if (live()) dispatch({ type: "accepted", restored: true });
      },
    };
    void opsRef.current
      .restore(key, events)
      .catch((): AutoSegOutcome => false)
      .then((outcome) => {
        if (!live() || keyRef.current !== key) return;
        if (outcome === true) return;
        if (typeof outcome === "object" && outcome) {
          // A saved failure stays blocked only when the runtime is unavailable.
          dispatch({
            type: "fail",
            failure: outcome.failure,
            retryable: outcome.retryable,
            reasons: outcome.reasons,
          });
          return;
        }
        if (rememberedSegmentationStart(key) === key) {
          // This tab already submitted these scans. Do not POST again; the doctor retries.
          dispatch({ type: "fail", failure: "segmentation", retryable: true });
          return;
        }
        dispatch({ type: "restore_none" });
      });
  }, []);

  // A result already loaded for these scans (e.g. back from Rebuild Scans) is simply ready.
  useEffect(() => {
    if (!input.sourceKey || !input.hasCurrentResult) return;
    if (state.key === input.sourceKey && state.phase !== "idle" && state.phase !== "restoring")
      return;
    runIdRef.current += 1;
    dispatch({ type: "restore", key: input.sourceKey });
    dispatch({ type: "accepted", restored: true });
  }, [input.sourceKey, input.hasCurrentResult, state.key, state.phase]);

  useEffect(() => {
    if (!input.active || !input.sourceKey) return;
    const action = autoSegEntryAction({
      state,
      key: input.sourceKey,
      hasCurrentResult: input.hasCurrentResult,
    });
    if (action === "restore") runEntry(input.sourceKey);
  }, [input.active, input.sourceKey, input.hasCurrentResult, state, runEntry]);

  // Source replaced while a result was shown: drop the stale phase so re-entry starts clean.
  useEffect(() => {
    if (state.key && input.sourceKey && state.key !== input.sourceKey) {
      runIdRef.current += 1;
      dispatch({ type: "reset" });
    }
  }, [state.key, input.sourceKey]);

  useEffect(() => {
    if (state.phase !== "preparing_review") return;
    if (input.displayed) {
      dispatch({ type: "displayed" });
      return;
    }
    const timer = window.setTimeout(
      () => dispatch({ type: "displayed" }),
      AUTO_SEG_DISPLAY_TIMEOUT_MS,
    );
    return () => window.clearTimeout(timer);
  }, [state.phase, input.displayed]);

  useEffect(() => {
    if (state.phase !== "complete") return;
    const completionDelay = input.automatic
      ? AUTO_SEG_AUTOMATIC_COMPLETION_MS
      : AUTO_SEG_COMPLETION_MS;
    const timer = window.setTimeout(() => dispatch({ type: "settled" }), completionDelay);
    return () => window.clearTimeout(timer);
  }, [input.automatic, state.phase]);

  useEffect(() => {
    if (startedForRef.current && startedForRef.current !== input.sourceKey) {
      startedForRef.current = null;
    }
  }, [input.sourceKey]);

  // Automation submits once after the saved-run read finds nothing. A failure stays failed.
  // Deferred so a Strict Mode remount cancels the first schedule and submits once.
  useEffect(() => {
    const key = input.sourceKey;
    if (
      !shouldAutoStartSegmentation({
        mode: input.automatic ? "automatic" : "manual",
        active: input.active,
        phase: state.phase,
        stateKey: state.key,
        sourceKey: key,
        hasCurrentResult: input.hasCurrentResult,
        alreadyStartedKey: startedForRef.current ?? rememberedSegmentationStart(key),
      })
    ) {
      return;
    }
    let cancelled = false;
    const handle = window.setTimeout(() => {
      if (cancelled || !key) return;
      if (startedForRef.current === key || rememberedSegmentationStart(key) === key) return;
      if (!presentAutoSegmentation(stateRef.current).canRun) return;
      if (stateRef.current.phase !== "idle" || stateRef.current.key !== key) return;
      startedForRef.current = key;
      rememberSegmentationStart(key);
      runSegment(key);
    }, 0);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [input.automatic, input.active, input.sourceKey, input.hasCurrentResult, state, runSegment]);

  // One request at a time: Run is ignored while anything is in flight or a current result exists.
  const run = useCallback(() => {
    const key = keyRef.current;
    if (!key) return;
    if (!presentAutoSegmentation(stateRef.current).canRun) return;
    runSegment(key);
  }, [runSegment]);

  const retry = useCallback(() => {
    const key = keyRef.current;
    const current = stateRef.current;
    if (!key || current.phase !== "failed" || !presentAutoSegmentation(current).canRetry) return;
    const pending = (["upper", "lower"] as const).filter((arch) => current.arches[arch] !== "done");
    runSegment(key, pending);
  }, [runSegment]);

  return { state, view: presentAutoSegmentation(state), run, retry };
}
