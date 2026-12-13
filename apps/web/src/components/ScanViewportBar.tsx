export type ScanArchMode = "both" | "upper" | "lower";
export type ScanStandardView = "occlusal" | "front" | "right";

interface ScanViewportBarProps {
  archMode: ScanArchMode;
  onArchMode: (mode: ScanArchMode) => void;
  onFitAll: () => void;
  onFitArch?: () => void;
  onStandardView?: (preset: ScanStandardView) => void;
  /** True when the opaque mesh is the imported scan, not segmented teeth. */
  scanPrimary: boolean;
  /** Restored bytes are a local viewing cache, not server provenance. */
  localCache?: boolean;
}

/** Arch visibility and fit for the scan-first viewport. Does not invent clinical layers. */
export function ScanViewportBar({
  archMode,
  onArchMode,
  onFitAll,
  onFitArch,
  onStandardView,
  scanPrimary,
  localCache = false,
}: ScanViewportBarProps): JSX.Element {
  const modes: { id: ScanArchMode; label: string }[] = [
    { id: "both", label: "Both" },
    { id: "upper", label: "Upper" },
    { id: "lower", label: "Lower" },
  ];
  const views: { id: ScanStandardView; label: string }[] = [
    { id: "front", label: "Front" },
    { id: "occlusal", label: "Occlusal" },
    { id: "right", label: "Right" },
  ];
  return (
    <div className="scan-viewport-chrome">
      <div className="scan-viewport-bar" data-testid="scan-viewport-bar">
        <div className="scan-viewport-arches" role="group" aria-label="Arch visibility">
          {modes.map((mode) => (
            <button
              key={mode.id}
              type="button"
              className={archMode === mode.id ? "viewer-tool is-active" : "viewer-tool"}
              aria-pressed={archMode === mode.id}
              data-testid={`scan-arch-${mode.id}`}
              onClick={() => onArchMode(mode.id)}
            >
              {mode.label}
            </button>
          ))}
        </div>
        {onStandardView ? (
          <div className="scan-viewport-views" role="group" aria-label="Standard views">
            {views.map((view) => (
              <button
                key={view.id}
                type="button"
                className="viewer-tool"
                data-testid={`scan-view-${view.id}`}
                onClick={() => onStandardView(view.id)}
              >
                {view.label}
              </button>
            ))}
          </div>
        ) : null}
        <button type="button" className="viewer-tool" data-testid="fit-all" onClick={onFitAll}>
          Fit case
        </button>
        {onFitArch ? (
          <button
            type="button"
            className="viewer-tool"
            data-testid="fit-arch"
            onClick={onFitArch}
            disabled={archMode === "both"}
            title={archMode === "both" ? "Select Upper or Lower to fit one arch." : `Fit ${archMode} arch`}
          >
            Fit arch
          </button>
        ) : null}
      </div>
      <p className="scan-viewport-caption" data-testid="scan-geometry-caption">
        {scanPrimary ? "Imported scan · not a segmentation" : "Imported scan under review geometry"}
        {localCache ? (
          <span className="scan-viewport-cache" data-testid="local-scan-cache">
            Local viewing cache
          </span>
        ) : null}
      </p>
    </div>
  );
}
