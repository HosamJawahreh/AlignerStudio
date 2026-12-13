/**
 * Doctor Mode vs Technical Mode — presentation chrome only.
 * Domain truth always remains available; Technical Mode surfaces it.
 */

import { create } from "zustand";

export type WorkspaceExperienceMode = "doctor" | "technical";

export interface DoctorModeState {
  experienceMode: WorkspaceExperienceMode;
  /** Presentation WOW layer (presentation-only numbering, gingiva, guides). */
  presentationWowEnabled: boolean;
  setExperienceMode: (mode: WorkspaceExperienceMode) => void;
  toggleExperienceMode: () => void;
  setPresentationWowEnabled: (enabled: boolean) => void;
}

export const useDoctorModeStore = create<DoctorModeState>((set, get) => ({
  experienceMode: "doctor",
  presentationWowEnabled: true,
  setExperienceMode: (mode) => set({ experienceMode: mode }),
  toggleExperienceMode: () =>
    set({ experienceMode: get().experienceMode === "doctor" ? "technical" : "doctor" }),
  setPresentationWowEnabled: (enabled) => set({ presentationWowEnabled: enabled }),
}));

export function isDoctorMode(mode: WorkspaceExperienceMode): boolean {
  return mode === "doctor";
}

export function doctorModeChromeClass(mode: WorkspaceExperienceMode): string {
  return mode === "doctor" ? "is-doctor-mode" : "is-technical-mode";
}
