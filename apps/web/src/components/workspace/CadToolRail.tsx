import type { ReactNode } from "react";
import { CadTooltip } from "../../design-system/radix";
import type { WorkflowStepId } from "../../workflow";
import { WORKFLOW_DEFINITIONS } from "../../workflow";

const RAIL_TOOLS: readonly {
  id: WorkflowStepId;
  label: string;
  glyph: string;
}[] = WORKFLOW_DEFINITIONS.map((step) => ({
  id: step.id,
  label: step.doctorLabel,
  glyph: (
    {
      "case-intake": "C",
      analysis: "R",
      "treatment-setup": "S",
      staging: "St",
      refinement: "A",
      validation: "V",
      production: "P",
    } as const
  )[step.id],
}));

export interface CadToolRailProps {
  workspace: WorkflowStepId;
  railMode: "collapsed" | "expanded";
  onToggleRail: () => void;
  onSelectWorkspace: (id: WorkflowStepId) => void;
  navigationAllowed: (id: WorkflowStepId) => boolean;
  stepReason: (id: WorkflowStepId) => string | null;
  /** When true, hide duplicate workflow step icons (top nav owns navigation). */
  hideWorkflowIcons?: boolean;
  onOpenSettings?: () => void;
  children: ReactNode;
}

/** Icon rail + expandable contextual panel. Domain content stays in children. */
export function CadToolRail({
  workspace,
  railMode,
  onToggleRail,
  onSelectWorkspace,
  navigationAllowed,
  stepReason,
  hideWorkflowIcons = false,
  onOpenSettings,
  children,
}: CadToolRailProps): JSX.Element {
  return (
    <aside
      className={`cad-panel cad-tools v11-tool-rail is-${railMode}${hideWorkflowIcons ? " is-tools-only" : ""}`}
      data-testid="v11-tool-rail"
      data-rail-mode={railMode}
      data-workflow-icons={hideWorkflowIcons ? "hidden" : "visible"}
      aria-label="Contextual tool rail"
    >
      <div className="v11-rail-icons" data-testid="v11-rail-icons">
        <CadTooltip content={railMode === "expanded" ? "Collapse tools" : "Expand tools"} side="right">
          <button
            type="button"
            className="v11-rail-icon-button"
            data-testid="v11-rail-toggle"
            aria-label={railMode === "expanded" ? "Collapse tool rail" : "Expand tool rail"}
            onClick={onToggleRail}
          >
            {railMode === "expanded" ? "«" : "»"}
          </button>
        </CadTooltip>
        {hideWorkflowIcons
          ? null
          : RAIL_TOOLS.map((tool) => {
              const id = tool.id;
              const allowed = navigationAllowed(id);
              const reason = stepReason(id);
              const title = allowed ? tool.label : `${tool.label} · ${reason ?? "Locked"}`;
              return (
                <CadTooltip key={id} content={title} side="right">
                  <button
                    type="button"
                    className={`v11-rail-icon-button${workspace === id ? " is-current" : ""}${allowed ? "" : " is-locked"}`}
                    data-testid={`v11-rail-tool-${id}`}
                    data-locked={allowed ? "false" : "true"}
                    aria-current={workspace === id ? "step" : undefined}
                    aria-label={`Open ${title}`}
                    onClick={() => onSelectWorkspace(id)}
                  >
                    <span aria-hidden="true">{tool.glyph}</span>
                  </button>
                </CadTooltip>
              );
            })}
        {onOpenSettings ? (
          <CadTooltip content="Viewer settings" side="right">
            <button
              type="button"
              className="v11-rail-icon-button v11-rail-settings"
              data-testid="v11-rail-settings"
              aria-label="Open viewer settings"
              onClick={onOpenSettings}
            >
              <span aria-hidden="true">⚙</span>
            </button>
          </CadTooltip>
        ) : null}
      </div>
      <div className="v11-rail-body" data-testid="v11-rail-body" hidden={railMode === "collapsed"}>
        {children}
      </div>
    </aside>
  );
}
