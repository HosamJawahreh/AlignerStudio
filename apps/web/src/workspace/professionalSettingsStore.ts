import { create } from "zustand";
import { persist } from "zustand/middleware";

export type ViewerBackground = "navy" | "charcoal" | "slate" | "light";
export type LabelDensity = "off" | "selected" | "all";
export type RenderQuality = "balanced" | "high" | "performance";

export interface ProfessionalSettingsState {
  background: ViewerBackground;
  labels: LabelDensity;
  showToothNumbers: boolean;
  showGrid: boolean;
  showAxes: boolean;
  showViewCube: boolean;
  wireframe: boolean;
  autoFit: boolean;
  selectionOutline: boolean;
  orbitSensitivity: "slow" | "standard" | "fast";
  renderQuality: RenderQuality;
  setBackground: (value: ViewerBackground) => void;
  setLabels: (value: LabelDensity) => void;
  setShowToothNumbers: (value: boolean) => void;
  setShowGrid: (value: boolean) => void;
  setShowAxes: (value: boolean) => void;
  setShowViewCube: (value: boolean) => void;
  setWireframe: (value: boolean) => void;
  setAutoFit: (value: boolean) => void;
  setSelectionOutline: (value: boolean) => void;
  setOrbitSensitivity: (value: "slow" | "standard" | "fast") => void;
  setRenderQuality: (value: RenderQuality) => void;
  reset: () => void;
}

const defaults = {
  background: "navy" as ViewerBackground,
  labels: "selected" as LabelDensity,
  showToothNumbers: false,
  showGrid: false,
  showAxes: false,
  showViewCube: true,
  wireframe: false,
  autoFit: true,
  selectionOutline: true,
  orbitSensitivity: "standard" as "slow" | "standard" | "fast",
  renderQuality: "balanced" as RenderQuality,
};

export const useProfessionalSettingsStore = create<ProfessionalSettingsState>()(
  persist(
    (set) => ({
      ...defaults,
      setBackground: (background) => set({ background }),
      setLabels: (labels) => set({ labels }),
      setShowToothNumbers: (showToothNumbers) => set({ showToothNumbers }),
      setShowGrid: (showGrid) => set({ showGrid }),
      setShowAxes: (showAxes) => set({ showAxes }),
      setShowViewCube: (showViewCube) => set({ showViewCube }),
      setWireframe: (wireframe) => set({ wireframe }),
      setAutoFit: (autoFit) => set({ autoFit }),
      setSelectionOutline: (selectionOutline) => set({ selectionOutline }),
      setOrbitSensitivity: (orbitSensitivity) => set({ orbitSensitivity }),
      setRenderQuality: (renderQuality) => set({ renderQuality }),
      reset: () => set(defaults),
    }),
    { name: "alignerstudio-professional-settings" },
  ),
);
