/**
 * ArchForm-style contextual refine tools.
 * Idle: Fit only (Upper/Lower live on the viewport).
 * Selected: Sculpt · Smooth · Isolate · Fit · Done (+ Brush while editing).
 */

export type SegmentationToolContext = "view" | "tooth" | "boundary" | "rebuild";

export interface ContextualSegmentationToolsProps {
  context: SegmentationToolContext;
  activeTool?: "select" | "sculpt" | "smooth";
  onSelectTool?: (tool: "select" | "sculpt" | "smooth") => void;
  onFitAll: () => void;
  toothSelected?: boolean;
  onDoneEditing?: () => void;
  onIsolate?: () => void;
  isolateActive?: boolean;
  brushSize?: number;
  onBrushSize?: (size: number) => void;
  /** When false, Sculpt/Smooth are omitted (not shown disabled). */
  boundaryEditingAvailable?: boolean;
  reconstructionBusy?: boolean;
}

export function ContextualSegmentationTools({
  context,
  activeTool = "select",
  onSelectTool,
  onFitAll,
  toothSelected = false,
  onDoneEditing,
  onIsolate,
  isolateActive = false,
  brushSize = 4,
  onBrushSize,
  boundaryEditingAvailable = false,
  reconstructionBusy = false,
}: ContextualSegmentationToolsProps): JSX.Element {
  const busy = reconstructionBusy;
  const editing = activeTool === "sculpt" || activeTool === "smooth";
  void context;

  if (!toothSelected) {
    return (
      <div
        className="cad-contextual-tools is-minimal is-overlay is-idle"
        data-testid="contextual-segmentation-tools"
        data-tool-context="view"
        data-active-tool={activeTool}
      >
        <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
          <button
            type="button"
            className="cad-tool-btn is-active"
            data-testid="tool-fit-all"
            disabled={busy}
            onClick={onFitAll}
          >
            Fit
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      className="cad-contextual-tools is-minimal is-overlay is-tooth"
      data-testid="contextual-segmentation-tools"
      data-tool-context={context}
      data-active-tool={activeTool}
    >
      <div className="cad-contextual-tools-label">Refine</div>
      <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
        {boundaryEditingAvailable ? (
          <>
            <button
              type="button"
              className={`cad-tool-btn ${activeTool === "sculpt" ? "is-active" : ""}`}
              data-testid="tool-sculpt"
              disabled={busy}
              onClick={() => onSelectTool?.("sculpt")}
            >
              Sculpt
            </button>
            <button
              type="button"
              className={`cad-tool-btn ${activeTool === "smooth" ? "is-active" : ""}`}
              data-testid="tool-smooth"
              disabled={busy}
              onClick={() => onSelectTool?.("smooth")}
            >
              Smooth
            </button>
          </>
        ) : null}
        {onIsolate ? (
          <button
            type="button"
            className={`cad-tool-btn ${isolateActive ? "is-active" : ""}`}
            data-testid="tool-isolate"
            disabled={busy}
            onClick={onIsolate}
          >
            Isolate
          </button>
        ) : null}
        <button
          type="button"
          className="cad-tool-btn"
          data-testid="tool-fit-all"
          disabled={busy}
          onClick={onFitAll}
        >
          Fit
        </button>
      </div>

      {onDoneEditing ? (
        <div className="cad-contextual-tools-group" data-testid="tools-done-group">
          <button
            type="button"
            className="cad-tool-btn is-emphasis"
            data-testid="tool-done-editing"
            disabled={busy}
            onClick={onDoneEditing}
          >
            Done
          </button>
        </div>
      ) : null}

      {editing && boundaryEditingAvailable && onBrushSize ? (
        <label className="cad-tool-slider" data-testid="tool-brush-size">
          <span>Brush</span>
          <input
            type="range"
            min={1}
            max={12}
            value={brushSize}
            disabled={busy}
            onChange={(event) => onBrushSize(Number(event.target.value))}
          />
        </label>
      ) : null}
    </div>
  );
}
