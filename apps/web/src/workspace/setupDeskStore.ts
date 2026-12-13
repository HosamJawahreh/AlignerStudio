/**
 * UX-3 / UX-4 — Treatment Setup + Staging CAD desk presentation store.
 * UI/tool state only. TreatmentSession / review_bundle remain App/API truth.
 */

import { create } from "zustand";
import type { ApplianceMode } from "./appliancePresentation";
import type { StagingDeskMode, StagingMetricDimension } from "./stagingPresentation";
import type { FinalSummaryDomain } from "./finalReviewPresentation";
import type { ProductionItemId } from "./productionPresentation";
import type { FindingSeverityBand } from "./validationPresentation";

export type SetupCadTool = "select" | "move" | "rotate" | "measure";
export type DentalSurfaceMode = "map" | "table";
export type SetupCoordinateFrame = "WORLD" | "CROWN_AXIS";

export interface SetupDeskState {
  activeTool: SetupCadTool;
  dentalSurfaceMode: DentalSurfaceMode;
  /** WORLD always; CROWN_AXIS only when App confirms a reviewed axis exists. */
  coordinateFrame: SetupCoordinateFrame;
  crownAxisAvailable: boolean;
  showTargetGhost: boolean;
  showMovementVectors: boolean;
  showGeometricContact: boolean;
  /** UX-4 staging desk. */
  stagingMode: StagingDeskMode;
  showMovementLayer: boolean;
  showArchSummary: boolean;
  stagingMetric: StagingMetricDimension;
  /** UX-5 appliance CAD desk (UI-only; TreatmentSession remains App truth). */
  applianceMode: ApplianceMode;
  selectedIprSiteId: string | null;
  selectedAttachmentDefinitionId: string | null;
  showAllIpr: boolean;
  /** UX-6 validation desk (UI-only). */
  selectedFindingId: string | null;
  validationSeverityFilter: FindingSeverityBand | "all";
  /** UX-7 production desk (UI-only). */
  selectedProductionItemId: ProductionItemId | null;
  exportManifestOpen: boolean;
  /** UX-8 final review desk (UI-only). */
  selectedFinalDomain: FinalSummaryDomain | null;
  setActiveTool: (tool: SetupCadTool) => void;
  setDentalSurfaceMode: (mode: DentalSurfaceMode) => void;
  setCoordinateFrame: (frame: SetupCoordinateFrame) => void;
  setCrownAxisAvailable: (available: boolean) => void;
  setShowTargetGhost: (show: boolean) => void;
  setShowMovementVectors: (show: boolean) => void;
  setShowGeometricContact: (show: boolean) => void;
  setStagingMode: (mode: StagingDeskMode) => void;
  setShowMovementLayer: (show: boolean) => void;
  setShowArchSummary: (show: boolean) => void;
  setStagingMetric: (metric: StagingMetricDimension) => void;
  setApplianceMode: (mode: ApplianceMode) => void;
  setSelectedIprSiteId: (siteId: string | null) => void;
  setSelectedAttachmentDefinitionId: (definitionId: string | null) => void;
  setShowAllIpr: (show: boolean) => void;
  setSelectedFindingId: (findingId: string | null) => void;
  setValidationSeverityFilter: (band: FindingSeverityBand | "all") => void;
  setSelectedProductionItemId: (id: ProductionItemId | null) => void;
  setExportManifestOpen: (open: boolean) => void;
  setSelectedFinalDomain: (domain: FinalSummaryDomain | null) => void;
  /** Map Move/Rotate tools onto TransformControls modes. */
  gizmoModeFromTool: () => "translate" | "rotate";
}

export const useSetupDeskStore = create<SetupDeskState>((set, get) => ({
  activeTool: "select",
  dentalSurfaceMode: "map",
  coordinateFrame: "WORLD",
  crownAxisAvailable: false,
  showTargetGhost: true,
  showMovementVectors: false,
  showGeometricContact: true,
  stagingMode: "simple",
  showMovementLayer: false,
  showArchSummary: false,
  stagingMetric: "translation",
  applianceMode: null,
  selectedIprSiteId: null,
  selectedAttachmentDefinitionId: "rectangular",
  showAllIpr: false,
  selectedFindingId: null,
  validationSeverityFilter: "all",
  selectedProductionItemId: null,
  exportManifestOpen: false,
  selectedFinalDomain: null,
  setActiveTool: (tool) => set({ activeTool: tool }),
  setDentalSurfaceMode: (mode) => set({ dentalSurfaceMode: mode }),
  setCoordinateFrame: (frame) => {
    if (frame === "CROWN_AXIS" && !get().crownAxisAvailable) {
      set({ coordinateFrame: "WORLD" });
      return;
    }
    set({ coordinateFrame: frame });
  },
  setCrownAxisAvailable: (available) =>
    set((state) => ({
      crownAxisAvailable: available,
      coordinateFrame: available ? state.coordinateFrame : "WORLD",
    })),
  setShowTargetGhost: (show) => set({ showTargetGhost: show }),
  setShowMovementVectors: (show) => set({ showMovementVectors: show }),
  setShowGeometricContact: (show) => set({ showGeometricContact: show }),
  setStagingMode: (mode) =>
    set({
      stagingMode: mode,
      showMovementLayer: mode === "advanced",
      showArchSummary: mode === "advanced",
    }),
  setShowMovementLayer: (show) => set({ showMovementLayer: show }),
  setShowArchSummary: (show) => set({ showArchSummary: show }),
  setStagingMetric: (metric) => set({ stagingMetric: metric }),
  setApplianceMode: (mode) =>
    set({
      applianceMode: mode,
      showGeometricContact: mode === "ipr" ? true : get().showGeometricContact,
    }),
  setSelectedIprSiteId: (siteId) => set({ selectedIprSiteId: siteId }),
  setSelectedAttachmentDefinitionId: (definitionId) =>
    set({ selectedAttachmentDefinitionId: definitionId }),
  setShowAllIpr: (show) => set({ showAllIpr: show }),
  setSelectedFindingId: (findingId) => set({ selectedFindingId: findingId }),
  setValidationSeverityFilter: (band) => set({ validationSeverityFilter: band }),
  setSelectedProductionItemId: (id) => set({ selectedProductionItemId: id }),
  setExportManifestOpen: (open) => set({ exportManifestOpen: open }),
  setSelectedFinalDomain: (domain) => set({ selectedFinalDomain: domain }),
  gizmoModeFromTool: () => (get().activeTool === "rotate" ? "rotate" : "translate"),
}));

export function isPrescriptionLockedForTooth(
  locks: readonly string[] | null | undefined,
  tooth: { toothRef?: string | null; fdiNumber?: number | null; instanceId?: number | null; arch?: string | null },
): boolean {
  if (!locks?.length) return false;
  const candidates = new Set<string>();
  if (tooth.toothRef) candidates.add(tooth.toothRef.toLowerCase());
  if (tooth.fdiNumber != null) candidates.add(String(tooth.fdiNumber));
  if (tooth.instanceId != null) {
    candidates.add(String(tooth.instanceId));
    if (tooth.arch) candidates.add(`${tooth.arch}:instance:${tooth.instanceId}`.toLowerCase());
  }
  return locks.some((lock) => candidates.has(String(lock).trim().toLowerCase()));
}
