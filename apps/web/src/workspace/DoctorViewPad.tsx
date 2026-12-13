/**
 * Compact Doctor Mode view pad for Screen 2.
 * Camera / presentation only — does not alter clinical geometry.
 */

import { DOCTOR_VIEW_CAMERAS } from "./doctorViewCamera";

export type DoctorViewId = "front" | "three_quarter" | "upper" | "lower";

export interface DoctorViewPadProps {
  onView: (view: DoctorViewId) => void;
  disabled?: boolean;
  activeView?: DoctorViewId | null;
}

const VIEWS = DOCTOR_VIEW_CAMERAS;

export function DoctorViewPad({
  onView,
  disabled = false,
  activeView = null,
}: DoctorViewPadProps): JSX.Element {
  return (
    <div
      className="cad-doctor-view-pad"
      data-testid="doctor-view-pad"
      role="group"
      aria-label="Camera views"
    >
      {VIEWS.map((view) => (
        <button
          key={view.id}
          type="button"
          className={`cad-doctor-view-pad-btn${activeView === view.id ? " is-active" : ""}`}
          data-testid={view.testId}
          disabled={disabled}
          onPointerDown={(event) => {
            event.preventDefault();
            event.stopPropagation();
          }}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            onView(view.id);
          }}
        >
          {view.label}
        </button>
      ))}
    </div>
  );
}
