/**
 * Manual / Automation, shared by every doctor surface.
 * The choice is remembered and read by the workspace that starts scan preparation.
 */

import { useProcessModeStore, type ProcessMode } from "./processModeStore";

const NOTES: Record<ProcessMode, string> = {
  automatic: "Scans are prepared for you. Later steps wait for your confirmation.",
  manual: "Nothing starts until you use the tools.",
};

export function ProcessModeSwitch({ note = false }: { note?: boolean }): JSX.Element {
  const mode = useProcessModeStore((state) => state.mode);
  const setMode = useProcessModeStore((state) => state.setMode);

  return (
    <div className="process-mode" data-mode={mode}>
      <div
        className="process-mode-switch"
        role="group"
        aria-label="Process"
        data-testid="process-mode-switch"
        data-process-mode={mode}
        title={NOTES[mode]}
      >
        <button
          type="button"
          aria-pressed={mode === "manual"}
          data-testid="process-mode-manual"
          onClick={() => setMode("manual")}
        >
          Manual
        </button>
        <button
          type="button"
          aria-pressed={mode === "automatic"}
          data-testid="process-mode-automatic"
          onClick={() => setMode("automatic")}
        >
          Automation
        </button>
      </div>
      {note ? (
        <p className="process-mode-note" data-testid="process-mode-note">
          {NOTES[mode]}
        </p>
      ) : null}
    </div>
  );
}
