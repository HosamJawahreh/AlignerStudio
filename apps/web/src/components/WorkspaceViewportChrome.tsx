/**
 * Compact doctor viewport chrome (V1.1 UX-2).
 * Primary: Arch / Isolate / Gingiva / Scan. Engineering readiness stays in Details.
 */

import type { CaseDentalIntelligencePayload } from "@alignerstudio/contracts";
import { formatTruthState } from "../analysisPresentation";
import {
  createOverlayRegistry,
  type OverlayRegistry,
} from "../viewer/workspace";

export type ArchIsolationMode = "both" | "upper" | "lower";

const DOCTOR_OVERLAY_IDS = ["original_scan", "gingiva"] as const;
const SECONDARY_OVERLAY_IDS = ["target_ghost", "movement_vectors", "tooth_labels"] as const;

interface WorkspaceViewportChromeProps {
  archMode: ArchIsolationMode;
  onArchMode: (mode: ArchIsolationMode) => void;
  isolateSelected: boolean;
  onIsolateSelected: (value: boolean) => void;
  selectedToothKey: string | null;
  dentalIntelligence?: CaseDentalIntelligencePayload | null;
  overlayRegistry?: OverlayRegistry;
  onOverlayVisibility?: (id: string, visible: boolean) => void;
}

export function WorkspaceViewportChrome({
  archMode,
  onArchMode,
  isolateSelected,
  onIsolateSelected,
  selectedToothKey,
  dentalIntelligence = null,
  overlayRegistry,
  onOverlayVisibility,
}: WorkspaceViewportChromeProps): JSX.Element {
  const registry = overlayRegistry ?? createOverlayRegistry();
  const readiness = dentalIntelligence?.capability_readiness;
  const doctorOverlays = registry.overlays.filter(
    (item) => item.enabled && (DOCTOR_OVERLAY_IDS as readonly string[]).includes(item.id),
  );
  const secondaryOverlays = registry.overlays.filter(
    (item) => item.enabled && (SECONDARY_OVERLAY_IDS as readonly string[]).includes(item.id),
  );

  return (
    <div className="workspace-viewport-chrome" data-testid="workspace-viewport-chrome">
      <div className="chrome-group" aria-label="Arch isolation">
        <span className="eyebrow">Arch</span>
        {(
          [
            ["both", "Both"],
            ["upper", "Upper"],
            ["lower", "Lower"],
          ] as const
        ).map(([mode, label]) => (
          <button
            key={mode}
            type="button"
            className={`viewer-tool ${archMode === mode ? "is-active" : ""}`}
            data-testid={`arch-mode-${mode}`}
            onClick={() => onArchMode(mode)}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          className={`viewer-tool ${isolateSelected ? "is-active" : ""}`}
          data-testid="isolate-selected-tooth"
          disabled={!selectedToothKey}
          onClick={() => onIsolateSelected(!isolateSelected)}
          title="Isolate selected tooth"
        >
          Isolate
        </button>
      </div>

      <div className="chrome-group" aria-label="Presentation layers" data-testid="viewport-presentation-layers">
        {doctorOverlays.map((item) => {
          const short = item.id === "original_scan" ? "Scan" : item.id === "gingiva" ? "Gingiva" : item.label;
          return (
            <div className="chrome-layer-pair" key={item.id} role="group" aria-label={short}>
              <span className="eyebrow">{short}</span>
              <button
                type="button"
                className={`viewer-tool ${item.visible ? "is-active" : ""}`}
                data-testid={`viewport-layer-${item.id}-on`}
                disabled={!onOverlayVisibility}
                onClick={() => onOverlayVisibility?.(item.id, true)}
              >
                {item.id === "original_scan" ? "Show" : "On"}
              </button>
              <button
                type="button"
                className={`viewer-tool ${!item.visible ? "is-active" : ""}`}
                data-testid={`viewport-layer-${item.id}-off`}
                disabled={!onOverlayVisibility}
                onClick={() => onOverlayVisibility?.(item.id, false)}
              >
                {item.id === "original_scan" ? "Hide" : "Off"}
              </button>
            </div>
          );
        })}
      </div>

      <details className="chrome-group chrome-details" data-testid="viewport-chrome-details">
        <summary>Details</summary>
        <div className="chrome-group" aria-label="Secondary overlays">
          {secondaryOverlays.map((item) => (
            <label className="toggle-row chrome-overlay-toggle" key={item.id}>
              <input
                type="checkbox"
                checked={item.visible}
                disabled={!onOverlayVisibility}
                onChange={(event) => onOverlayVisibility?.(item.id, event.target.checked)}
              />
              <span>
                {item.label}
                <small> · {formatTruthState(item.truthState)}</small>
              </span>
            </label>
          ))}
        </div>
        {readiness ? (
          <div className="chrome-group chrome-readiness" aria-label="Intelligence readiness">
            <span className="eyebrow">Readiness</span>
            <div className="cad-stat-row">
              <span>Identity</span>
              <strong>{formatTruthState(readiness.identity_readiness)}</strong>
            </div>
            <div className="cad-stat-row">
              <span>Geometry</span>
              <strong>{formatTruthState(readiness.geometry_readiness)}</strong>
            </div>
            <div className="cad-stat-row">
              <span>Occlusion</span>
              <strong>{formatTruthState(readiness.occlusion_readiness)}</strong>
            </div>
            <div className="cad-stat-row">
              <span>Treatment setup</span>
              <strong>{formatTruthState(readiness.treatment_setup_readiness)}</strong>
            </div>
          </div>
        ) : null}
      </details>
    </div>
  );
}
