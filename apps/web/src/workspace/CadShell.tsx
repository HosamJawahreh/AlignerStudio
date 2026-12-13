/**
 * World-class CAD shell — post-segmentation doctor desk composition.
 * Dominant viewport. Contextual rail. Inspector opens only when needed.
 */

import type { ReactNode } from "react";
import { doctorModeChromeClass, type WorkspaceExperienceMode } from "./doctorModeStore";

export interface CadShellProps {
  experienceMode: WorkspaceExperienceMode;
  /** Compact top application / workflow bar. */
  header: ReactNode;
  /** Contextual left tools — only tools relevant to the current task. */
  toolRail: ReactNode;
  /** Dominant 3D viewport (+ overlays that must sit on the model). */
  viewport: ReactNode;
  /** Compact dental map navigation. */
  dentalMap?: ReactNode;
  /** Properties / review — omit or null when hidden. */
  inspector?: ReactNode | null;
  inspectorOpen?: boolean;
  /** Bottom workflow transport only. */
  transport?: ReactNode | null;
  onOpenSettings?: () => void;
  className?: string;
}

export function CadShell({
  experienceMode,
  header,
  toolRail,
  viewport,
  dentalMap = null,
  inspector = null,
  inspectorOpen = false,
  transport = null,
  onOpenSettings,
  className = "",
}: CadShellProps): JSX.Element {
  const open = Boolean(inspectorOpen && inspector);
  return (
    <div
      className={[
        "cad-shell-reset",
        doctorModeChromeClass(experienceMode),
        open ? "is-inspector-open" : "is-inspector-closed",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      data-testid="cad-shell-reset"
      data-experience-mode={experienceMode}
      data-inspector={open ? "open" : "closed"}
    >
      <header className="cad-shell-reset-header" data-testid="cad-shell-header">
        {header}
      </header>
      <div className="cad-shell-reset-body" data-testid="cad-shell-body">
        <aside className="cad-shell-reset-rail" data-testid="cad-shell-rail" aria-label="Tools">
          {toolRail}
          {onOpenSettings ? (
            <button
              type="button"
              className="cad-shell-settings"
              data-testid="cad-shell-settings"
              aria-label="Open viewer settings"
              onClick={onOpenSettings}
            >
              <span aria-hidden="true">⚙</span>
              <span>Settings</span>
            </button>
          ) : null}
        </aside>
        <main className="cad-shell-reset-stage" data-testid="cad-shell-stage">
          <div className="cad-shell-reset-viewport" data-testid="cad-shell-viewport">
            {viewport}
          </div>
          {dentalMap ? (
            <div className="cad-shell-reset-map" data-testid="cad-shell-map">
              {dentalMap}
            </div>
          ) : null}
          {transport ? (
            <div className="cad-shell-reset-transport" data-testid="cad-shell-transport">
              {transport}
            </div>
          ) : null}
        </main>
        {open ? (
          <aside
            className="cad-shell-reset-inspector"
            data-testid="cad-shell-inspector"
            aria-label="Inspector"
          >
            {inspector}
          </aside>
        ) : null}
      </div>
    </div>
  );
}
