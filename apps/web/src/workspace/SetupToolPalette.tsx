/**
 * UX-3 — Compact CAD tool palette for Treatment Setup rail.
 */

import { CadTooltip } from "../design-system/radix";
import type { SetupCadTool, SetupCoordinateFrame } from "./setupDeskStore";

export interface SetupToolPaletteProps {
  activeTool: SetupCadTool;
  onSelectTool: (tool: SetupCadTool) => void;
  coordinateFrame: SetupCoordinateFrame;
  crownAxisAvailable: boolean;
  onCoordinateFrame: (frame: SetupCoordinateFrame) => void;
  showTargetGhost: boolean;
  onToggleTargetGhost: () => void;
  showGeometricContact: boolean;
  onToggleGeometricContact: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  setupVersionLabel?: string | null;
  stagingRelationshipNote?: string | null;
}

const TOOLS: readonly { id: SetupCadTool; label: string; glyph: string }[] = [
  { id: "select", label: "Select", glyph: "Sel" },
  { id: "move", label: "Move", glyph: "Mov" },
  { id: "rotate", label: "Rotate", glyph: "Rot" },
  { id: "measure", label: "Measure", glyph: "Mea" },
];

export function SetupToolPalette({
  activeTool,
  onSelectTool,
  coordinateFrame,
  crownAxisAvailable,
  onCoordinateFrame,
  showTargetGhost,
  onToggleTargetGhost,
  showGeometricContact,
  onToggleGeometricContact,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  setupVersionLabel = null,
  stagingRelationshipNote = null,
}: SetupToolPaletteProps): JSX.Element {
  return (
    <section className="setup-tool-palette" data-testid="setup-tool-palette" aria-label="Setup CAD tools">
      <div className="setup-tool-palette-header">
        <span className="eyebrow">Setup CAD</span>
        {setupVersionLabel ? <small data-testid="setup-cad-version">{setupVersionLabel}</small> : null}
      </div>
      <div className="setup-tool-row" role="toolbar" aria-label="Manipulation tools">
        {TOOLS.map((tool) => (
          <CadTooltip key={tool.id} content={tool.label} side="right">
            <button
              type="button"
              className={`setup-tool-button${activeTool === tool.id ? " is-active" : ""}`}
              data-testid={`setup-tool-${tool.id}`}
              aria-pressed={activeTool === tool.id}
              aria-label={tool.label}
              onClick={() => onSelectTool(tool.id)}
            >
              {tool.glyph}
            </button>
          </CadTooltip>
        ))}
      </div>
      <div className="setup-tool-row" role="group" aria-label="Coordinate frame">
        <button
          type="button"
          className={`setup-tool-chip${coordinateFrame === "WORLD" ? " is-active" : ""}`}
          data-testid="setup-frame-world"
          aria-pressed={coordinateFrame === "WORLD"}
          onClick={() => onCoordinateFrame("WORLD")}
        >
          World
        </button>
        <button
          type="button"
          className={`setup-tool-chip${coordinateFrame === "CROWN_AXIS" ? " is-active" : ""}`}
          data-testid="setup-frame-crown"
          aria-pressed={coordinateFrame === "CROWN_AXIS"}
          disabled={!crownAxisAvailable}
          title={
            crownAxisAvailable
              ? "Reviewed crown axis"
              : "Crown axis unavailable for this tooth"
          }
          onClick={() => onCoordinateFrame("CROWN_AXIS")}
        >
          Crown
        </button>
      </div>
      <div className="setup-tool-row">
        <button
          type="button"
          className={`setup-tool-chip${showTargetGhost ? " is-active" : ""}`}
          data-testid="setup-toggle-target"
          aria-pressed={showTargetGhost}
          onClick={onToggleTargetGhost}
        >
          Target
        </button>
        <button
          type="button"
          className={`setup-tool-chip${showGeometricContact ? " is-active" : ""}`}
          data-testid="setup-toggle-contact"
          aria-pressed={showGeometricContact}
          onClick={onToggleGeometricContact}
        >
          Contact
        </button>
      </div>
      <div className="setup-tool-row">
        <button
          type="button"
          className="setup-tool-chip"
          data-testid="setup-undo"
          disabled={!canUndo}
          onClick={onUndo}
        >
          Undo
        </button>
        <button
          type="button"
          className="setup-tool-chip"
          data-testid="setup-redo"
          disabled={!canRedo}
          onClick={onRedo}
        >
          Redo
        </button>
      </div>
      {stagingRelationshipNote ? (
        <p className="setup-tool-note" data-testid="setup-staging-relationship">
          {stagingRelationshipNote}
        </p>
      ) : null}
      {!crownAxisAvailable ? (
        <p className="setup-tool-note" data-testid="setup-axis-unavailable">
          World frame only. Crown axis unavailable for this tooth.
        </p>
      ) : null}
    </section>
  );
}
