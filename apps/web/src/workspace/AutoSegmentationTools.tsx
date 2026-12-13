/**
 * Segmentation — doctor-facing step. One action, Run Auto Segmentation (no markers, no slider);
 * the rail reports the result and keeps Fit at hand.
 */

import { AUTO_SEG_COPY } from "./autoSegmentation";
import type { GingivaDesignMode } from "./gingivaDesign";

export interface AutoSegmentationToolsProps {
  busy?: boolean;
  /** Real segmented and identified teeth for the current scans are on screen. */
  ready?: boolean;
  failed?: boolean;
  /** Run Auto Segmentation is available. */
  canRun?: boolean;
  /** Automation is running this step; the doctor does not press Run. */
  automatic?: boolean;
  /** Saved-case view that must not start model or automatic processing. */
  previewOnly?: boolean;
  onResumeProcessing?: () => void;
  onRun?: () => void;
  onFit: () => void;
  statusMessage?: string | null;
  details?: readonly string[];
  technicalMode?: boolean;
  gingivaSurfaceMode?: GingivaDesignMode;
  gingivaSurfaceSummary?: string | null;
  onGingivaSurfaceMode?: (mode: GingivaDesignMode) => void;
  scanBaseDesignSummary?: string | null;
  scanBaseDesignLoading?: boolean;
  scanBaseDesignVisible?: boolean;
  scanBaseEdgeProfileMm?: number;
  onScanBaseEdgeProfileChange?: (value: number) => void;
  onGenerateScanBaseDesign?: (edgeProfileMm?: number) => void;
  onToggleScanBaseDesign?: () => void;
}

export function AutoSegmentationTools({
  busy = false,
  ready = false,
  failed = false,
  canRun = false,
  automatic = false,
  previewOnly = false,
  onResumeProcessing,
  onRun,
  onFit,
  statusMessage = null,
  details,
  technicalMode = false,
  gingivaSurfaceMode = "existing",
  gingivaSurfaceSummary = null,
  onGingivaSurfaceMode,
  scanBaseDesignSummary,
  scanBaseDesignLoading = false,
  scanBaseDesignVisible = true,
  scanBaseEdgeProfileMm = 0.8,
  onScanBaseEdgeProfileChange,
  onGenerateScanBaseDesign,
  onToggleScanBaseDesign,
}: AutoSegmentationToolsProps): JSX.Element {
  return (
    <div
      className="cad-contextual-tools is-minimal is-overlay is-auto-segmentation"
      data-testid="auto-segmentation-tools"
      data-tool-context="auto-segmentation"
      data-segmentation-ready={ready ? "true" : "false"}
    >
      <div className="cad-contextual-tools-label">Segmentation</div>
      <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
        {automatic ? null : (
          <button
            type="button"
            className={`cad-tool-btn is-run${ready ? " is-completed" : ""}`}
            data-testid="run-auto-segmentation"
            disabled={previewOnly || busy || !canRun || !onRun}
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              onRun?.();
            }}
            onPointerDown={(event) => event.stopPropagation()}
          >
            <span>{AUTO_SEG_COPY.run}</span>
            {ready ? (
              <span
                className="cad-tool-check"
                aria-hidden="true"
                data-testid="segmentation-teeth-mark"
              >
                ✓
              </span>
            ) : null}
          </button>
        )}
        <button
          type="button"
          className="cad-tool-btn"
          data-testid="tool-fit-all"
          disabled={busy}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            onFit();
          }}
          onPointerDown={(event) => event.stopPropagation()}
        >
          Fit
        </button>
      </div>
      {previewOnly ? (
        <div className="gingiva-surface-ab" role="status" data-testid="screen2-preview-only">
          <span>Preview only · processing is paused.</span>
          <button
            type="button"
            className="viewer-tool"
            data-testid="screen2-resume-processing"
            onClick={onResumeProcessing}
            disabled={!onResumeProcessing}
          >
            Resume processing
          </button>
        </div>
      ) : null}
      {gingivaSurfaceSummary && onGingivaSurfaceMode ? (
        <div className="gingiva-surface-ab" role="group" aria-label="Gingiva design preview">
          <span className="gingiva-surface-ab__label">Gingiva</span>
          <button
            type="button"
            className={`viewer-tool ${gingivaSurfaceMode === "existing" ? "is-active" : ""}`}
            data-testid="gingiva-surface-existing"
            aria-pressed={gingivaSurfaceMode === "existing"}
            title="Show the source scan with its original face labels."
            onClick={() => onGingivaSurfaceMode("existing")}
          >
            Scan
          </button>
          <button
            type="button"
            className={`viewer-tool ${gingivaSurfaceMode === "independent_observed" ? "is-active" : ""}`}
            data-testid="gingiva-surface-independent"
            aria-pressed={gingivaSurfaceMode === "independent_observed"}
            title="Show the separate presentation copy of source faces classified as observed gingiva."
            onClick={() => onGingivaSurfaceMode("independent_observed")}
          >
            Observed
          </button>
          <button
            type="button"
            className={`viewer-tool ${gingivaSurfaceMode === "designed" ? "is-active" : ""}`}
            data-testid="gingiva-surface-designed"
            aria-pressed={gingivaSurfaceMode === "designed"}
            title="Generate and show the separate source-bound collar and papilla proposal."
            onClick={() => onGingivaSurfaceMode("designed")}
          >
            Design
          </button>
            <button
              type="button"
              className={`viewer-tool ${gingivaSurfaceMode === "s7_4" ? "is-active" : ""}`}
              data-testid="gingiva-surface-s7-4"
              aria-pressed={gingivaSurfaceMode === "s7_4"}
              onClick={() => onGingivaSurfaceMode("s7_4")}
              title="Run the Screen 2 reconstruction engines and show their versioned, review-only gingiva and base output."
            >
              Geometry Engine Preview
            </button>
          <button
            type="button"
            className={`viewer-tool ${gingivaSurfaceMode === "combined" ? "is-active" : ""}`}
            data-testid="gingiva-surface-combined"
            aria-pressed={gingivaSurfaceMode === "combined"}
            title="Compare observed gingiva and the separate design proposal together."
            onClick={() => onGingivaSurfaceMode("combined")}
          >
            Both
          </button>
          {gingivaSurfaceMode === "designed" || gingivaSurfaceMode === "combined" ? (
            <>
              <button
                type="button"
                className="viewer-tool"
                data-testid="gingiva-design-keep-preview"
                onClick={() => onGingivaSurfaceMode("combined")}
                title="Keep the generated geometry visible for this case review. Clinical approval remains separate."
              >
                Keep preview
              </button>
              <button
                type="button"
                className="viewer-tool"
                data-testid="gingiva-design-discard-preview"
                onClick={() => onGingivaSurfaceMode("existing")}
                title="Discard the design from the current view. The source scan and saved design artifact remain unchanged."
              >
                Discard
              </button>
            </>
          ) : null}
          <small data-testid="gingiva-surface-summary" title={gingivaSurfaceSummary}>
            {gingivaSurfaceSummary}
          </small>
        </div>
      ) : null}
      {onGenerateScanBaseDesign ? (
        <div className="gingiva-surface-ab" role="group" aria-label="Scan base design preview">
          <span className="gingiva-surface-ab__label">Base</span>
          <label className="scan-base-edge-profile-control" htmlFor="scan-base-edge-profile">
            Edge profile <output>{scanBaseEdgeProfileMm.toFixed(1)} mm</output>
          </label>
          <input
            id="scan-base-edge-profile"
            data-testid="scan-base-edge-profile"
            type="range"
            min="0"
            max="2"
            step="0.1"
            value={scanBaseEdgeProfileMm}
            disabled={scanBaseDesignLoading || busy}
            onChange={(event) => onScanBaseEdgeProfileChange?.(Number(event.target.value))}
          />
          <button
            type="button"
            className="viewer-tool"
            data-testid="scan-base-design-generate"
            disabled={scanBaseDesignLoading || busy}
            onClick={() => onGenerateScanBaseDesign(scanBaseEdgeProfileMm)}
          >
            {scanBaseDesignLoading ? "Building…" : scanBaseDesignSummary ? "Rebuild preview" : "Create preview"}
          </button>
          {scanBaseDesignSummary && onToggleScanBaseDesign ? (
            <button
              type="button"
              className="viewer-tool"
              data-testid="scan-base-design-toggle"
              aria-pressed={scanBaseDesignVisible}
              onClick={onToggleScanBaseDesign}
            >
              {scanBaseDesignVisible ? "Hide preview" : "Show preview"}
            </button>
          ) : null}
          {scanBaseDesignSummary ? (
            <small data-testid="scan-base-design-summary">{scanBaseDesignSummary}</small>
          ) : null}
        </div>
      ) : null}
      <p
        className={`cad-tool-status${ready ? " is-complete" : ""}${failed ? " is-failed" : ""}`}
        data-testid="auto-segmentation-status"
      >
        {statusMessage}
      </p>
      {technicalMode && details?.length ? (
        <div className="cad-tool-run-details" data-testid="segmentation-run-details" aria-live="polite">
          {details.map((detail, index) => <p key={`${index}:${detail}`}>{detail}</p>)}
        </div>
      ) : null}
    </div>
  );
}
