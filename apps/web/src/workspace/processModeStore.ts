/**
 * How the doctor moves through a case.
 * Automatic starts Prepare Scans, Segmentation, and Rebuild Scans, then moves on when each
 * current result is ready. Manual waits for Run and Next. Verify waits for the doctor in both modes.
 */

import { create } from "zustand";

export type ProcessMode = "manual" | "automatic";

const STORAGE_KEY = "alignerstudio.process-mode";

function readStoredMode(): ProcessMode {
  try {
    return localStorage.getItem(STORAGE_KEY) === "manual" ? "manual" : "automatic";
  } catch {
    return "automatic";
  }
}

function rememberMode(mode: ProcessMode): void {
  try {
    localStorage.setItem(STORAGE_KEY, mode);
  } catch {
    /* Private browsing can reject storage; the in-memory choice still applies. */
  }
}

export interface ProcessModeState {
  mode: ProcessMode;
  setMode: (mode: ProcessMode) => void;
}

export const useProcessModeStore = create<ProcessModeState>((set) => ({
  mode: readStoredMode(),
  setMode: (mode) => {
    rememberMode(mode);
    set({ mode });
  },
}));

/** Scan preparation starts by itself only in Automatic, and only on Prepare Scans. */
export function automaticScanPreparationEnabled(
  mode: ProcessMode,
  onPrepareScans: boolean,
): boolean {
  return mode === "automatic" && onPrepareScans;
}
