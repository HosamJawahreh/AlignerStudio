/**
 * Compact contextual tooth inspector for post-segmentation Review.
 * No engineering vocabulary. Opens only when a tooth is selected.
 */

export interface CadToothInspectorProps {
  label: string;
  archLabel: string | null;
  unresolved: boolean;
  identityEstablished: boolean;
  onFit: () => void;
  onIsolate: () => void;
  isolateActive: boolean;
  onHide: () => void;
  hidden: boolean;
  onClear: () => void;
  nextHint?: string | null;
  experienceMode?: "doctor" | "technical";
  technicalRef?: string | null;
}

export function CadToothInspector({
  label,
  archLabel,
  unresolved,
  identityEstablished,
  onFit,
  onIsolate,
  isolateActive,
  onHide,
  hidden,
  onClear,
  nextHint = "Verify the boundary, then continue.",
  experienceMode = "doctor",
  technicalRef = null,
}: CadToothInspectorProps): JSX.Element {
  const doctor = experienceMode === "doctor";
  return (
    <section
      className="cad-tooth-inspector"
      data-testid="cad-tooth-inspector"
      data-experience-mode={experienceMode}
    >
      <header className="cad-tooth-inspector-header">
        <div>
          <span className="eyebrow">{archLabel ?? "Tooth"}</span>
          <h2 data-testid="cad-tooth-inspector-label">{label}</h2>
        </div>
        <button
          type="button"
          className="text-button"
          data-testid="cad-tooth-inspector-clear"
          onClick={onClear}
        >
          Clear
        </button>
      </header>

      <p className="cad-tooth-inspector-status" data-testid="cad-tooth-inspector-status">
        {identityEstablished
          ? "Ready"
          : unresolved
            ? "Needs review"
            : "Review"}
      </p>

      <div className="cad-tooth-inspector-actions">
        <button type="button" className="secondary-button" data-testid="inspector-fit" onClick={onFit}>
          Fit
        </button>
        <button
          type="button"
          className={`secondary-button ${isolateActive ? "is-active" : ""}`}
          data-testid="inspector-isolate"
          onClick={onIsolate}
        >
          {isolateActive ? "Exit isolate" : "Isolate"}
        </button>
        <button
          type="button"
          className={`secondary-button ${hidden ? "is-active" : ""}`}
          data-testid="inspector-hide"
          onClick={onHide}
        >
          {hidden ? "Show" : "Hide"}
        </button>
      </div>

      {nextHint ? (
        <p className="cad-tooth-inspector-hint" data-testid="cad-tooth-inspector-hint">
          {nextHint}
        </p>
      ) : null}

      {!doctor && technicalRef ? (
        <details className="cad-tooth-inspector-technical" data-testid="cad-tooth-inspector-technical">
          <summary>Technical</summary>
          <p>{technicalRef}</p>
        </details>
      ) : null}
    </section>
  );
}
