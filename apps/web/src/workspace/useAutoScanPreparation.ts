import { useCallback, useEffect, useRef, useState } from "react";
import {
  archPreparedKey,
  preparedShaKey,
  shouldAutoStartPreparation,
  type AutoPrepArch,
  type AutoScanPreparationStatus,
} from "./autoScanPreparation";

export interface AutoScanPreparationApi {
  getAutoScanPreparation(caseId: string): Promise<AutoScanPreparationStatus>;
  startAutoScanPreparation(caseId: string, options?: { retry?: boolean }): Promise<AutoScanPreparationStatus>;
}

export interface UseAutoScanPreparationResult {
  status: AutoScanPreparationStatus | null;
  requestError: string | null;
  showCompletion: boolean;
  /** Ready automatic arches whose prepared scan is not displayed yet (see ``displayedKeys``). */
  awaitingDisplay: AutoPrepArch[];
  retry: () => void;
}

const COMPLETION_MS = 2600;
const ARCHES: readonly AutoPrepArch[] = ["upper", "lower"];

/**
 * Drives Edit Scans automatic preparation from the persisted backend stage.
 * ``onArchReady`` fires once per arch as soon as that arch's automatic result is ready, so the
 * viewport can show it without waiting for the other arch. ``onReady`` fires once per final
 * result (both arches), including after a refresh.
 */
export function useAutoScanPreparation(input: {
  caseId: string | null;
  enabled: boolean;
  api: AutoScanPreparationApi;
  onReady: (status: AutoScanPreparationStatus, key: string) => void;
  onArchReady?: (arch: AutoPrepArch, status: AutoScanPreparationStatus, key: string) => void;
  /** Changes whenever the active prepared scans change (manual tools), so the stage is re-read. */
  refreshKey?: string;
  /** Per arch, the ``onArchReady`` key whose prepared scan the viewport now shows. */
  displayedKeys?: Partial<Record<AutoPrepArch, string | null>>;
  currentSourceShas?: Partial<Record<AutoPrepArch, string | null | undefined>>;
  /**
   * While not ``enabled`` (another Screen 2 step is open), read the persisted stage so a reused
   * prepared result still shows as prepared. Read-only: never starts a run or fires the callbacks.
   */
  observe?: boolean;
  pollMs?: number;
}): UseAutoScanPreparationResult {
  const {
    caseId,
    enabled,
    api,
    onReady,
    onArchReady,
    refreshKey = "",
    pollMs = 1000,
    displayedKeys,
    currentSourceShas,
    observe = false,
  } = input;
  const [status, setStatus] = useState<AutoScanPreparationStatus | null>(null);
  const [requestError, setRequestError] = useState<string | null>(null);
  const [showCompletion, setShowCompletion] = useState(false);
  const readyKeyRef = useRef<string | null>(null);
  const archKeysRef = useRef<Record<AutoPrepArch, string | null>>({ upper: null, lower: null });
  const sawPreparingRef = useRef(false);
  const startedForRef = useRef<string | null>(null);
  const onReadyRef = useRef(onReady);
  onReadyRef.current = onReady;
  const onArchReadyRef = useRef(onArchReady);
  onArchReadyRef.current = onArchReady;

  useEffect(() => {
    setStatus(null);
    setRequestError(null);
    setShowCompletion(false);
    readyKeyRef.current = null;
    archKeysRef.current = { upper: null, lower: null };
    sawPreparingRef.current = false;
    startedForRef.current = null;
  }, [caseId]);

  const absorb = useCallback((next: AutoScanPreparationStatus) => {
    setStatus(next);
    setRequestError(null);
    if (next.stage === "PREPARING_SCAN") sawPreparingRef.current = true;
    for (const arch of ARCHES) {
      const archKey = archPreparedKey(next, arch);
      if (archKey && archKey !== archKeysRef.current[arch]) {
        archKeysRef.current[arch] = archKey;
        onArchReadyRef.current?.(arch, next, archKey);
      } else if (!archKey && next.arches[arch]?.stage !== "READY_FOR_MARKERS") {
        archKeysRef.current[arch] = null;
      }
    }
    const key = preparedShaKey(next);
    if (key && key !== readyKeyRef.current) {
      readyKeyRef.current = key;
      if (sawPreparingRef.current) setShowCompletion(true);
      onReadyRef.current(next, key);
    }
  }, []);

  useEffect(() => {
    if (!enabled || !caseId) return undefined;
    let cancelled = false;
    let timer: number | null = null;
    const tick = async () => {
      try {
        let next = await api.getAutoScanPreparation(caseId);
        if (cancelled) return;
        const startKey = `${caseId}:${next.arches.upper?.source_sha256 ?? ""}:${next.arches.lower?.source_sha256 ?? ""}`;
        if (shouldAutoStartPreparation(next) && startedForRef.current !== startKey) {
          startedForRef.current = startKey;
          sawPreparingRef.current = true;
          next = await api.startAutoScanPreparation(caseId);
          if (cancelled) return;
        }
        absorb(next);
        if (next.stage === "PREPARING_SCAN" || next.run?.active) {
          timer = window.setTimeout(() => void tick(), pollMs);
        }
      } catch (error) {
        if (!cancelled) setRequestError(error instanceof Error ? error.message : String(error));
      }
    };
    void tick();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [absorb, api, caseId, enabled, pollMs, refreshKey, status?.run?.run_id]);

  useEffect(() => {
    if (enabled || !observe || !caseId) return undefined;
    let cancelled = false;
    Promise.resolve()
      .then(() => api.getAutoScanPreparation(caseId))
      .then((next) => {
        if (!cancelled) setStatus(next);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [api, caseId, enabled, observe, refreshKey]);

  const awaitingDisplay = displayedKeys
    ? ARCHES.filter((arch) => {
        const key = archPreparedKey(status, arch, currentSourceShas);
        return key !== null && displayedKeys[arch] !== key;
      })
    : [];
  const displayPending = awaitingDisplay.length > 0;

  // The completion message is timed from the moment both prepared scans are on screen.
  useEffect(() => {
    if (!showCompletion || displayPending) return undefined;
    const timer = window.setTimeout(() => setShowCompletion(false), COMPLETION_MS);
    return () => window.clearTimeout(timer);
  }, [showCompletion, displayPending]);

  const retry = useCallback(() => {
    if (!caseId) return;
    sawPreparingRef.current = true;
    setRequestError(null);
    void api
      .startAutoScanPreparation(caseId, { retry: true })
      .then((next) => absorb(next))
      .catch((error: unknown) => setRequestError(error instanceof Error ? error.message : String(error)));
  }, [absorb, api, caseId]);

  return { status, requestError, showCompletion, awaitingDisplay, retry };
}
