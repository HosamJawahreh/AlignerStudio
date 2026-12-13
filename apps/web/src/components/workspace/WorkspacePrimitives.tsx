import type { ReactNode } from "react";

// V1.1 CAD shell primitives — presentation structure for viewport-dominant workspace.
// Domain panels remain unchanged; chrome only.

interface AppShellProps {
  children: ReactNode;
}

export function AppShell({ children }: AppShellProps): JSX.Element {
  return (
    <div className="cad-shell as-shell v11-shell" data-testid="v11-shell">
      {children}
    </div>
  );
}

interface WorkflowHeaderProps {
  children: ReactNode;
}

export function WorkflowHeader({ children }: WorkflowHeaderProps): JSX.Element {
  return (
    <header className="cad-header as-topbar v11-topbar" data-testid="v11-topbar">
      {children}
    </header>
  );
}

interface PanelProps {
  children: ReactNode;
  className?: string;
}

/** @deprecated Prefer CadToolRail for V1.1 — kept for compatibility. */
export function LeftToolPanel({ children, className = "" }: PanelProps): JSX.Element {
  return (
    <aside className={`cad-panel cad-tools as-panel as-panel-left ${className}`}>{children}</aside>
  );
}

export function RightInspector({ children, className = "" }: PanelProps): JSX.Element {
  return (
    <aside
      className={`cad-panel cad-inspector as-panel as-panel-right v11-inspector ${className}`}
      data-testid="v11-inspector"
    >
      {children}
    </aside>
  );
}

export function BottomTimeline({ children, className = "" }: PanelProps): JSX.Element {
  return (
    <div className={`cad-timeline v11-timeline ${className}`} data-testid="v11-timeline">
      {children}
    </div>
  );
}

export function WorkspaceContainer({ children, className = "" }: PanelProps): JSX.Element {
  return (
    <main
      className={`cad-workspace as-workspace v11-workspace ${className}`}
      data-testid="v11-workspace"
    >
      {children}
    </main>
  );
}

/** Reserved host for UX-3 first-class dental map — layout slot only. */
export function DentalMapSurface({ children, className = "" }: PanelProps): JSX.Element {
  return (
    <div className={`v11-dental-map-surface ${className}`} data-testid="v11-dental-map-surface">
      {children}
    </div>
  );
}

export function ViewerOverlay({ children }: PanelProps): JSX.Element {
  return <div className="cad-viewer-overlay">{children}</div>;
}

export function StatusBar({ children }: PanelProps): JSX.Element {
  return <div className="cad-statusbar as-statusbar">{children}</div>;
}
