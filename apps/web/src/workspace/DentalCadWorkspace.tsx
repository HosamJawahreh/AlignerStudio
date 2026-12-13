/**
 * Legacy UX-2 desk wrapper — superseded for doctor post-segmentation by
 * `CadShell` / `PostSegmentationDesk`. Kept for reference / non-wired callers.
 */

import type { ReactNode } from "react";
import { doctorModeChromeClass, type WorkspaceExperienceMode } from "./doctorModeStore";

export interface DentalCadWorkspaceProps {
  experienceMode: WorkspaceExperienceMode;
  reviewDesk?: ReactNode;
  toolRail?: ReactNode;
  viewport: ReactNode;
  dentalMap: ReactNode;
  inspector?: ReactNode;
  timeline?: ReactNode;
  className?: string;
}

export function DentalCadWorkspace({
  experienceMode,
  reviewDesk = null,
  toolRail = null,
  viewport,
  dentalMap,
  inspector = null,
  timeline = null,
  className = "",
}: DentalCadWorkspaceProps): JSX.Element {
  return (
    <div
      className={`dental-cad-desk ${doctorModeChromeClass(experienceMode)} ${className}`.trim()}
      data-testid="dental-cad-desk"
      data-experience-mode={experienceMode}
    >
      {reviewDesk ? <div className="dental-cad-desk-review">{reviewDesk}</div> : null}
      <div className="dental-cad-desk-body">
        {toolRail ? <aside className="dental-cad-desk-rail">{toolRail}</aside> : null}
        <div className="dental-cad-desk-stage">
          <div className="dental-cad-desk-viewport">{viewport}</div>
          {inspector ? <aside className="dental-cad-desk-inspector">{inspector}</aside> : null}
        </div>
      </div>
      <div className="dental-cad-desk-map">{dentalMap}</div>
      {timeline ? <div className="dental-cad-desk-timeline">{timeline}</div> : null}
    </div>
  );
}
