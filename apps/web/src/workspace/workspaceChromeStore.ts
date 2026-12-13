/**
 * V1.1 presentation/workspace chrome store.
 *
 * Holds UI layout + tool presentation state only.
 * Clinical/domain truth (TreatmentSession, review_bundle, validation) stays in App/API.
 */

import { create } from "zustand";

export type ToolRailMode = "collapsed" | "expanded";
export type InspectorMode = "collapsed" | "expanded";
export type TimelineMode = "compact" | "expanded" | "hidden";

export interface WorkspaceChromeState {
  toolRailMode: ToolRailMode;
  inspectorMode: InspectorMode;
  timelineMode: TimelineMode;
  /** Slot reserved for UX-3 first-class dental map without another shell rewrite. */
  dentalMapSurfaceReady: boolean;
  setToolRailMode: (mode: ToolRailMode) => void;
  toggleToolRail: () => void;
  setInspectorMode: (mode: InspectorMode) => void;
  toggleInspector: () => void;
  setTimelineMode: (mode: TimelineMode) => void;
  /** Case intake needs an expanded rail for forms; CAD desks prefer compact. */
  preferRailForWorkspace: (workspace: string) => void;
}

export const useWorkspaceChromeStore = create<WorkspaceChromeState>((set, get) => ({
  toolRailMode: "expanded",
  inspectorMode: "expanded",
  timelineMode: "compact",
  dentalMapSurfaceReady: true,
  setToolRailMode: (mode) => set({ toolRailMode: mode }),
  toggleToolRail: () =>
    set({ toolRailMode: get().toolRailMode === "expanded" ? "collapsed" : "expanded" }),
  setInspectorMode: (mode) => set({ inspectorMode: mode }),
  toggleInspector: () =>
    set({ inspectorMode: get().inspectorMode === "expanded" ? "collapsed" : "expanded" }),
  setTimelineMode: (mode) => set({ timelineMode: mode }),
  preferRailForWorkspace: (workspace) => {
    // Form-heavy intake expands. Post-segmentation CAD desks collapse the rail.
    if (workspace === "case-intake") {
      set({ toolRailMode: "expanded" });
      return;
    }
    if (workspace === "treatment-setup") {
      // UX-3: collapsed tool rail, open contextual inspector, compact timeline.
      set({ toolRailMode: "collapsed", inspectorMode: "expanded", timelineMode: "compact" });
      return;
    }
    if (workspace === "staging" || workspace === "refinement") {
      // UX-4: timeline-first staging desk; rail collapsed, inspector open for context.
      set({ toolRailMode: "collapsed", inspectorMode: "expanded", timelineMode: "compact" });
      return;
    }
    if (workspace === "validation") {
      // UX-6: compact review desk in inspector; viewport remains primary.
      set({ toolRailMode: "collapsed", inspectorMode: "expanded", timelineMode: "compact" });
      return;
    }
    if (workspace === "production") {
      // UX-7: production readiness desk in inspector; viewport remains primary.
      set({ toolRailMode: "collapsed", inspectorMode: "expanded", timelineMode: "compact" });
      return;
    }
    if (workspace === "analysis") {
      // CAD desks: collapsed rail + collapsed inspector so the viewport dominates.
      set({ toolRailMode: "collapsed", inspectorMode: "collapsed" });
      return;
    }
    set({ toolRailMode: "expanded" });
  },
}));

export function workspaceShellClassNames(state: {
  toolRailMode: ToolRailMode;
  inspectorMode: InspectorMode;
  timelineMode: TimelineMode;
}): string {
  return [
    "cad-workspace",
    "v11-workspace",
    `is-rail-${state.toolRailMode}`,
    `is-inspector-${state.inspectorMode}`,
    `is-timeline-${state.timelineMode}`,
    state.inspectorMode === "collapsed" ? "is-inspector-minimized" : "",
  ]
    .filter(Boolean)
    .join(" ");
}
