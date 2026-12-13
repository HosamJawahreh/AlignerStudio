/**
 * Compact dark-CAD view pad — real camera presets (not decorative).
 * Upper / Lower / Front / Back / Left / Right / Home
 */

import type { CameraPresetId } from "../viewer/workspace/cameraNavigation";

export type ViewPadAction = CameraPresetId | "home";

export interface ViewPadProps {
  onView: (action: ViewPadAction) => void;
  disabled?: boolean;
}

const CELL: Array<{ id: ViewPadAction; label: string; testId: string; className: string }> = [
  { id: "upper", label: "Upper", testId: "view-pad-upper", className: "is-north" },
  { id: "left", label: "Left", testId: "view-pad-left", className: "is-west" },
  { id: "home", label: "Home", testId: "view-pad-home", className: "is-center" },
  { id: "right", label: "Right", testId: "view-pad-right", className: "is-east" },
  { id: "front", label: "Front", testId: "view-pad-front", className: "is-mid" },
  { id: "back", label: "Back", testId: "view-pad-back", className: "is-mid-south" },
  { id: "lower", label: "Lower", testId: "view-pad-lower", className: "is-south" },
];

export function ViewPad({ onView, disabled = false }: ViewPadProps): JSX.Element {
  return (
    <div className="cad-view-pad" data-testid="cad-view-pad" role="group" aria-label="Camera views">
      {CELL.map((cell) => (
        <button
          key={cell.id}
          type="button"
          className={`cad-view-pad-btn ${cell.className}`}
          data-testid={cell.testId}
          disabled={disabled}
          onPointerDown={(event) => {
            event.preventDefault();
            event.stopPropagation();
          }}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            onView(cell.id);
          }}
        >
          {cell.label}
        </button>
      ))}
    </div>
  );
}
