/**
 * Drives Rebuild Scans.
 *
 * Entering the step with a current segmentation only reads each arch's server state: a current
 * rebuild is shown again, a job still running elsewhere is followed, and nothing new is requested.
 * Manual mode starts rebuild from Run. Automation submits once after that read, for the arches
 * that still need a run. Run Auto Rebuild (`run`) requests those arches, upper first; each arch
 * is polled on its own and shown the moment it is ready, so the upper arch is visible while the
 * lower one is still rebuilding. Try again (`retry`) re-runs only the failed arches. Camera, arch
 * visibility and selection never reach this hook.
 */

import { useCallback, useEffect, useReducer, useRef } from "react";
import {
  INITIAL_AUTO_RECON_STATE,
  RECON_ARCHES,
  archesToRun,
  autoReconPhase,
  shouldAutoStartReconstruction,
  autoReconReducer,
  presentAutoReconstruction,
  type AutoReconState,
  type AutoReconstructionView,
  type ReconArch,
  type ReconServerStatus,
} from "./autoReconstruction";

export interface UseAutoReconstructionInput {
  /** Doctor is on Rebuild Scans with a current segmentation and identity. */
  active: boolean;
  /** Segmentation + identity binding; a change makes the shown rebuild stale. */
  sourceKey: string | null;
  /** Ask the server to rebuild (or reuse) one arch. */
  start: (arch: ReconArch, force: boolean) => Promise<ReconServerStatus>;
  /** Read one arch's server state. */
  poll: (arch: ReconArch) => Promise<ReconServerStatus>;
  /**
   * Gate and load the arch's READY rebuild into the viewport: true when shown, otherwise the
   * failure code (the arch fails on its own; the other arch is unaffected).
   */
  show: (arch: ReconArch, status: ReconServerStatus) => Promise<true | string>;
  /** Automation submits once after the server read. Manual never does. */
  automatic?: boolean;
}

export const AUTO_RECON_POLL_MS = 1000;
export const AUTO_RECON_COMPLETION_MS = 2600;
export const AUTO_RECON_AUTOMATIC_COMPLETION_MS = 450;
/** A stale result is re-requested at most this many times per run before failing safely. */
const MAX_STALE_RESTARTS = 2;

type ArchMode = "check" | "start" | "force";

const sleep = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms));

export function useAutoReconstruction(input: UseAutoReconstructionInput): {
  state: AutoReconState;
  view: AutoReconstructionView;
  run: () => void;
  retry: () => void;
} {
  const [state, dispatch] = useReducer(autoReconReducer, INITIAL_AUTO_RECON_STATE);
  const keyRef = useRef(input.sourceKey);
  keyRef.current = input.sourceKey;
  const opsRef = useRef({ start: input.start, poll: input.poll, show: input.show });
  opsRef.current = { start: input.start, poll: input.poll, show: input.show };
  const runIdRef = useRef<Record<ReconArch, number>>({ upper: 0, lower: 0 });
  const stateRef = useRef(state);
  stateRef.current = state;
  const startedForRef = useRef<string | null>(null);

  const runArch = useCallback(
    async (
      key: string,
      arch: ReconArch,
      mode: ArchMode,
      order: { after?: Promise<void>; onStarted?: () => void } = {},
    ) => {
      const runId = ++runIdRef.current[arch];
      const live = () => runIdRef.current[arch] === runId && keyRef.current === key;
      const checking = mode === "check";
      let restarts = 0;
      try {
        if (order.after) await order.after;
        if (!live()) return;
        let status: ReconServerStatus;
        try {
          status = checking
            ? await opsRef.current.poll(arch)
            : await opsRef.current.start(arch, mode === "force");
        } finally {
          order.onStarted?.();
        }
        while (live()) {
          if (status.state === "none" || status.state === "stale") {
            // Entry never requests work: the arch waits for Run Auto Rebuild.
            if (checking) {
              dispatch({ type: "status", arch, status, checking: true });
              return;
            }
            if (status.state === "stale") {
              if (restarts >= MAX_STALE_RESTARTS) {
                dispatch({ type: "fail", arch, code: "inputs_changed" });
                return;
              }
              restarts += 1;
            }
            dispatch({ type: "status", arch, status });
            status = await opsRef.current.start(arch, false);
            continue;
          }
          dispatch({ type: "status", arch, status, checking });
          if (status.state === "failed") return;
          if (status.state === "ready") {
            const shown = await opsRef.current.show(arch, status).catch(() => "display_failed");
            if (!live()) return;
            dispatch(
              shown === true ? { type: "shown", arch } : { type: "fail", arch, code: shown },
            );
            return;
          }
          await sleep(AUTO_RECON_POLL_MS);
          if (!live()) return;
          status = await opsRef.current.poll(arch);
        }
      } catch {
        if (live()) dispatch({ type: "fail", arch, code: "request_failed" });
      }
    },
    [],
  );

  const runOrdered = useCallback(
    (key: string, arches: readonly ReconArch[], mode: ArchMode) => {
      // Upper is requested first and lower only once the server has accepted it, so the server
      // rebuilds upper first and lower waits its turn.
      if (arches.includes("upper") && arches.includes("lower")) {
        let upperStarted: () => void = () => undefined;
        const after = new Promise<void>((resolve) => {
          upperStarted = resolve;
        });
        void runArch(key, "upper", mode, { onStarted: upperStarted });
        void runArch(key, "lower", mode, { after });
        return;
      }
      for (const arch of arches) void runArch(key, arch, mode);
    },
    [runArch],
  );

  // Entry: read (never start) both arches for the current segmentation.
  useEffect(() => {
    if (!input.active || !input.sourceKey) return;
    if (state.key === input.sourceKey) return;
    const key = input.sourceKey;
    dispatch({ type: "enter", key });
    for (const arch of RECON_ARCHES) void runArch(key, arch, "check");
  }, [input.active, input.sourceKey, state.key, runArch]);

  // Segmentation replaced or no longer current: the shown rebuild is stale and must not stay
  // current. (An active step with a new key is re-entered by the effect above instead.)
  useEffect(() => {
    if (!state.key || state.key === input.sourceKey) return;
    if (input.active && input.sourceKey) return;
    runIdRef.current = { upper: runIdRef.current.upper + 1, lower: runIdRef.current.lower + 1 };
    dispatch({ type: "reset" });
  }, [state.key, input.sourceKey, input.active]);

  const phase = autoReconPhase(state);
  useEffect(() => {
    if (phase !== "complete") return;
    const completionDelay = input.automatic
      ? AUTO_RECON_AUTOMATIC_COMPLETION_MS
      : AUTO_RECON_COMPLETION_MS;
    const timer = window.setTimeout(() => dispatch({ type: "settled" }), completionDelay);
    return () => window.clearTimeout(timer);
  }, [input.automatic, phase]);

  const run = useCallback(() => {
    const key = keyRef.current;
    if (!key || stateRef.current.key !== key) return;
    const arches = archesToRun(stateRef.current);
    if (arches.length === 0) return;
    dispatch({ type: "run", arches });
    runOrdered(key, arches, "start");
  }, [runOrdered]);

  useEffect(() => {
    if (startedForRef.current && startedForRef.current !== input.sourceKey) {
      startedForRef.current = null;
    }
  }, [input.sourceKey]);

  // Automation submits once after the server read. A failed or already-running arch is not submitted again.
  // Deferred so a Strict Mode remount cancels the first schedule and submits once.
  useEffect(() => {
    const key = input.sourceKey;
    const phase = autoReconPhase(state);
    const needing = archesToRun(state);
    const anyFailed = RECON_ARCHES.some((arch) => state.arches[arch].state === "failed");
    if (
      !shouldAutoStartReconstruction({
        mode: input.automatic ? "automatic" : "manual",
        active: input.active,
        phase,
        sourceKey: key,
        stateKey: state.key,
        archesNeedingRun: needing.length,
        anyFailed,
        alreadyStartedKey: startedForRef.current,
      })
    ) {
      return;
    }
    let cancelled = false;
    const handle = window.setTimeout(() => {
      if (cancelled || !key) return;
      if (startedForRef.current === key) return;
      const current = stateRef.current;
      if (current.key !== key) return;
      const arches = archesToRun(current);
      if (arches.length === 0) return;
      if (RECON_ARCHES.some((arch) => current.arches[arch].state === "failed")) return;
      startedForRef.current = key;
      dispatch({ type: "run", arches });
      runOrdered(key, arches, "start");
    }, 0);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [input.automatic, input.active, input.sourceKey, state, runOrdered]);

  const retry = useCallback(() => {
    const key = keyRef.current;
    if (!key || stateRef.current.key !== key) return;
    const failed = RECON_ARCHES.filter((arch) => stateRef.current.arches[arch].state === "failed");
    const idle = RECON_ARCHES.filter((arch) => stateRef.current.arches[arch].state === "idle");
    if (failed.length === 0) return;
    for (const arch of failed) dispatch({ type: "retry", arch });
    if (idle.length) dispatch({ type: "run", arches: idle });
    for (const arch of failed) void runArch(key, arch, "force");
    for (const arch of idle) void runArch(key, arch, "start");
  }, [runArch]);

  return { state, view: presentAutoReconstruction(state), run, retry };
}
