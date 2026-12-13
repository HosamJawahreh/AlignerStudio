/**
 * Compact Extrude panel — dental CAD editing, not an engineering inspector.
 */

export interface ExtrudePanelProps {
  arch: "upper" | "lower";
  lengthMm: number;
  busy?: boolean;
  onArchChange: (arch: "upper" | "lower") => void;
  onLengthChange: (mm: number) => void;
  onPreview?: () => void;
  onDone: () => void;
  onCancel: () => void;
}

export function ExtrudePanel({
  arch,
  lengthMm,
  busy = false,
  onArchChange,
  onLengthChange,
  onPreview,
  onDone,
  onCancel,
}: ExtrudePanelProps): JSX.Element {
  return (
    <div className="cad-extrude-panel" data-testid="extrude-panel" role="dialog" aria-label="Extrude">
      <header className="cad-extrude-panel-head">
        <strong>Extrude</strong>
        <span>Create / adjust model base</span>
      </header>
      <div className="cad-extrude-arch" role="group" aria-label="Arch">
        <button
          type="button"
          className={`cad-extrude-chip ${arch === "upper" ? "is-active" : ""}`}
          data-testid="extrude-arch-upper"
          disabled={busy}
          onClick={() => onArchChange("upper")}
        >
          Upper
        </button>
        <button
          type="button"
          className={`cad-extrude-chip ${arch === "lower" ? "is-active" : ""}`}
          data-testid="extrude-arch-lower"
          disabled={busy}
          onClick={() => onArchChange("lower")}
        >
          Lower
        </button>
      </div>
      <label className="cad-extrude-length" htmlFor="extrude-length">
        <span>Length</span>
        <strong data-testid="extrude-length-value">{lengthMm.toFixed(1)} mm</strong>
      </label>
      <input
        id="extrude-length"
        className="cad-extrude-slider"
        data-testid="extrude-length"
        type="range"
        min={2}
        max={14}
        step={0.5}
        value={lengthMm}
        disabled={busy}
        onChange={(event) => onLengthChange(Number(event.target.value))}
      />
      <div className="cad-extrude-actions">
        {onPreview ? (
          <button
            type="button"
            className="cad-extrude-btn"
            data-testid="extrude-preview"
            disabled={busy}
            onClick={onPreview}
          >
            Preview
          </button>
        ) : null}
        <button
          type="button"
          className="cad-extrude-btn is-ghost"
          data-testid="extrude-cancel"
          disabled={busy}
          onClick={onCancel}
        >
          Cancel
        </button>
        <button
          type="button"
          className="cad-extrude-btn is-primary"
          data-testid="extrude-done"
          disabled={busy}
          onClick={onDone}
        >
          Done
        </button>
      </div>
    </div>
  );
}
