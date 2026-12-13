/**
 * Edit Scans contextual tools — real preparation operations only.
 * Fit is camera-only and never mutates source geometry.
 * Close Base stays internal (not a primary Doctor toolbar button).
 */

export type EditScansToolId =
  | "orient"
  | "trim"
  | "extrude"
  | "pinch"
  | "sculpt"
  | "smooth"
  | "clean"
  | "fit";

export interface EditScansToolsProps {
  busy?: boolean;
  /**
   * Automatic preparation finished for both arches: every tool shows a completion check and
   * stays disabled. The checks mark the automatic stage, never a tool the doctor used.
   */
  completed?: boolean;
  completedMessage?: string | null;
  activeTool?: EditScansToolId | null;
  onOrient: () => void;
  onTrim: () => void;
  onExtrude: () => void;
  onPinch: () => void;
  onSculpt: () => void;
  onSmooth: () => void;
  onClean: () => void;
  onFit: () => void;
  statusMessage?: string | null;
}

export const EDIT_SCANS_TOOLS: ReadonlyArray<{ id: EditScansToolId; label: string; testId: string }> = [
  { id: "orient", label: "Orient", testId: "tool-orient" },
  { id: "trim", label: "Trim", testId: "tool-trim" },
  { id: "extrude", label: "Extrude", testId: "tool-extrude" },
  { id: "pinch", label: "Pinch", testId: "tool-pinch" },
  { id: "sculpt", label: "Sculpt", testId: "tool-sculpt" },
  { id: "smooth", label: "Smooth", testId: "tool-smooth" },
  { id: "clean", label: "Clean", testId: "tool-clean" },
  { id: "fit", label: "Fit", testId: "tool-fit-all" },
];

export function EditScansTools({
  busy = false,
  completed = false,
  completedMessage = null,
  activeTool = null,
  onOrient,
  onTrim,
  onExtrude,
  onPinch,
  onSculpt,
  onSmooth,
  onClean,
  onFit,
  statusMessage = null,
}: EditScansToolsProps): JSX.Element {
  const handlers: Record<EditScansToolId, () => void> = {
    orient: onOrient,
    trim: onTrim,
    extrude: onExtrude,
    pinch: onPinch,
    sculpt: onSculpt,
    smooth: onSmooth,
    clean: onClean,
    fit: onFit,
  };

  return (
    <div
      className={`cad-contextual-tools is-minimal is-overlay is-edit-scans${completed ? " is-auto-complete" : ""}`}
      data-testid="edit-scans-tools"
      data-tool-context="edit-scans"
      data-active-tool={completed ? "none" : activeTool ?? "none"}
      data-auto-complete={completed ? "true" : "false"}
    >
      <div className="cad-contextual-tools-label">Prepare Scans</div>
      <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
        {EDIT_SCANS_TOOLS.map((tool) => (
          <button
            key={tool.id}
            type="button"
            className={`cad-tool-btn${!completed && activeTool === tool.id ? " is-active" : ""}${completed ? " is-completed" : ""}`}
            data-testid={tool.testId}
            data-completed={completed ? "true" : undefined}
            disabled={busy || completed}
            aria-describedby={completed ? "edit-scans-auto-complete" : undefined}
            onClick={(event) => {
              // Prevent UI clicks from reaching the viewport / OrbitControls.
              event.preventDefault();
              event.stopPropagation();
              if (completed) return;
              handlers[tool.id]();
            }}
            onPointerDown={(event) => {
              event.stopPropagation();
            }}
          >
            <span>{tool.label}</span>
            {completed ? (
              <span className="cad-tool-check" aria-hidden="true" data-testid={`${tool.testId}-check`}>
                ✓
              </span>
            ) : null}
          </button>
        ))}
      </div>
      {completed ? (
        <p
          className="cad-tool-status is-complete"
          id="edit-scans-auto-complete"
          data-testid="edit-scans-status"
        >
          {completedMessage}
        </p>
      ) : statusMessage ? (
        <p className="cad-tool-status" data-testid="edit-scans-status">
          {statusMessage}
        </p>
      ) : (
        <p className="cad-tool-status" data-testid="edit-scans-status">
          Fit frames the camera only. Other tools edit prepared scans — source uploads stay unchanged.
        </p>
      )}
    </div>
  );
}
