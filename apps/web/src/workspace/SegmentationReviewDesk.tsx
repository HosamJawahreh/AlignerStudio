/**
 * UX-2B / UX-2R / UX-10 — Compact segmentation review desk.
 * Doctor Mode: Select / Isolate / Hide / Fit / Review. Technical details stay folded.
 */

import type { SegmentationReviewModel } from "../interaction/model";
import { doctorizeLabel, doctorProgressTitle, doctorStatusLabel } from "./doctorTerminology";
import type { ReconstructionPhase } from "./reconstructionPresentation";
import type { GingivaDesignMode } from "./gingivaDesign";

export interface SegmentationReviewDeskProps {
  model: SegmentationReviewModel;
  upperCount: number;
  lowerCount: number;
  selectedLabel: string | null;
  isolateActive: boolean;
  onIsolateToggle: () => void;
  experienceMode: "doctor" | "technical";
  onToggleExperienceMode?: () => void;
  reconstructionPhase?: ReconstructionPhase;
  reconstructionMessage?: string | null;
  reconstructionBusy?: boolean;
  reconstructionAvailable?: boolean;
  onRebuild?: () => void;
  onEnterVerify?: () => void;
  presentationBaseAvailable?: boolean;
  showPresentationBase?: boolean;
  onTogglePresentationBase?: () => void;
  presentationBaseTechnicalNote?: string | null;
  showCervicalBoundaries?: boolean;
  onToggleCervicalBoundaries?: () => void;
  /** Honest capability — do not claim brush edits if face map is unsafe. */
  boundaryEditingState?: "READY" | "NOT_AVAILABLE";
  boundaryEditingReason?: string | null;
  onFitSelected?: () => void;
  onHideSelected?: () => void;
  selectedHidden?: boolean;
  /** Model prediction vs derived refinement — never label refined as AI prediction. */
  segmentationLabelView?: "original" | "refined";
  onSegmentationLabelView?: (view: "original" | "refined") => void;
  refinementTechnicalNote?: string | null;
  gingivaSurfaceAvailable?: boolean;
  gingivaSurfaceMode?: GingivaDesignMode;
  onGingivaSurfaceMode?: (mode: GingivaDesignMode) => void;
  gingivaSurfaceSummary?: string | null;
}

export function SegmentationReviewDesk({
  model,
  upperCount,
  lowerCount,
  selectedLabel,
  isolateActive,
  onIsolateToggle,
  experienceMode,
  onToggleExperienceMode,
  reconstructionPhase = "SEGMENTED",
  reconstructionMessage = null,
  reconstructionBusy = false,
  reconstructionAvailable = false,
  onRebuild,
  onEnterVerify,
  presentationBaseAvailable = false,
  showPresentationBase = true,
  onTogglePresentationBase,
  presentationBaseTechnicalNote = null,
  showCervicalBoundaries = false,
  onToggleCervicalBoundaries,
  boundaryEditingState = "NOT_AVAILABLE",
  boundaryEditingReason = "Face-level edit map not yet safe for freeform clinical editing.",
  onFitSelected,
  onHideSelected,
  selectedHidden = false,
  segmentationLabelView = "refined",
  onSegmentationLabelView,
  refinementTechnicalNote = null,
  gingivaSurfaceAvailable = false,
  gingivaSurfaceMode = "existing",
  onGingivaSurfaceMode,
  gingivaSurfaceSummary = null,
}: SegmentationReviewDeskProps): JSX.Element {
  const total = upperCount + lowerCount;
  const ready =
    model.kind === "real_model_inference" ||
    model.kind === "requires_review" ||
    model.kind === "fixture_test_only";
  const doctor = experienceMode === "doctor";
  const rebuilding =
    reconstructionPhase === "REBUILDING" ||
    reconstructionPhase === "BASE_BUILDING" ||
    reconstructionBusy;
  const rebuilt =
    reconstructionPhase === "REBUILT" ||
    reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
    reconstructionPhase === "VERIFY";

  const advancedControls = (
    <>
      {onSegmentationLabelView ? (
        <>
          <button
            type="button"
            className={`viewer-tool ${segmentationLabelView === "original" ? "is-active" : ""}`}
            data-testid="review-desk-seg-original"
            disabled={rebuilding}
            onClick={() => onSegmentationLabelView("original")}
            title="Show original segmentation labels."
          >
            Original
          </button>
          <button
            type="button"
            className={`viewer-tool ${segmentationLabelView === "refined" ? "is-active" : ""}`}
            data-testid="review-desk-seg-refined"
            disabled={rebuilding}
            onClick={() => onSegmentationLabelView("refined")}
            title="Show refined segmentation labels."
          >
            Refined
          </button>
        </>
      ) : null}
      {onToggleCervicalBoundaries ? (
        <button
          type="button"
          className={`viewer-tool ${showCervicalBoundaries ? "is-active" : ""}`}
          data-testid="review-desk-boundaries"
          disabled={rebuilding}
          onClick={onToggleCervicalBoundaries}
          title="Show tooth–gingiva boundary loops."
        >
          Boundaries {showCervicalBoundaries ? "ON" : "OFF"}
        </button>
      ) : null}
      {!doctor ? (
        <>
          <button
            type="button"
            className="viewer-tool"
            data-testid="review-desk-boundary-smooth"
            disabled
            title="Smooth cervical boundary — needs review. Safe face-map edit not ready."
            aria-disabled="true"
          >
            Smooth
          </button>
          <button
            type="button"
            className="viewer-tool"
            data-testid="review-desk-boundary-sculpt"
            disabled
            title="Sculpt cervical boundary — needs review. Safe face-map edit not ready."
            aria-disabled="true"
          >
            Sculpt
          </button>
        </>
      ) : null}
      {onRebuild ? (
        <button
          type="button"
          className={`viewer-tool ${rebuilt ? "is-active" : ""}`}
          data-testid="review-desk-rebuild"
          disabled={rebuilding || !reconstructionAvailable}
          onClick={onRebuild}
          title="Rebuild presentation dental model from verified segmentation."
        >
          {rebuilding ? "Updating…" : rebuilt ? "Updated" : "Rebuild"}
        </button>
      ) : null}
      {rebuilt && onEnterVerify ? (
        <button
          type="button"
          className={`viewer-tool ${reconstructionPhase === "VERIFY" ? "is-active" : ""}`}
          data-testid="review-desk-verify"
          onClick={onEnterVerify}
        >
          Verify
        </button>
      ) : null}
      {rebuilt && presentationBaseAvailable && onTogglePresentationBase ? (
        <button
          type="button"
          className={`viewer-tool ${showPresentationBase ? "is-active" : ""}`}
          data-testid="review-desk-base-toggle"
          onClick={onTogglePresentationBase}
          title="Toggle presentation base mesh."
        >
          Base {showPresentationBase ? "ON" : "OFF"}
        </button>
      ) : null}
    </>
  );

  return (
    <div
      className={`segmentation-review-desk${doctor ? " is-doctor-compact" : ""}`}
      data-testid="segmentation-review-desk"
      data-experience-mode={experienceMode}
      data-reconstruction-phase={reconstructionPhase}
    >
      <div className="segmentation-review-desk-primary">
        {doctor ? null : (
          <div>
            <span className="eyebrow">Segmentation</span>
            <strong data-testid="review-desk-status">
              {ready ? "Ready for review" : model.headline}
            </strong>
          </div>
        )}
        {doctor ? null : (
          <div className="segmentation-review-desk-counts" data-testid="review-desk-counts">
            <span>
              Upper <strong>{upperCount}</strong>
            </span>
            <span>
              Lower <strong>{lowerCount}</strong>
            </span>
            <span>
              Total <strong>{total}</strong>
            </span>
          </div>
        )}
        {doctor ? null : model.unresolvedIdentityLabel ? (
          <span className="segmentation-review-desk-chip" data-testid="review-desk-unresolved">
            {model.unresolvedIdentityLabel}
          </span>
        ) : null}
        {selectedLabel ? (
          <span className="segmentation-review-desk-chip is-selected" data-testid="review-desk-selected">
            {doctor ? selectedLabel : `Selected ${selectedLabel}`}
          </span>
        ) : (
          <span className="segmentation-review-desk-chip is-muted">
            {doctor ? "Select tooth" : "Select a tooth"}
          </span>
        )}
        <button
          type="button"
          className={`viewer-tool ${isolateActive ? "is-active" : ""}`}
          data-testid="review-desk-isolate"
          disabled={!selectedLabel || rebuilding}
          onClick={onIsolateToggle}
        >
          Isolate
        </button>
        {onHideSelected ? (
          <button
            type="button"
            className={`viewer-tool ${selectedHidden ? "is-active" : ""}`}
            data-testid="review-desk-hide-tooth"
            disabled={!selectedLabel || rebuilding}
            onClick={onHideSelected}
          >
            {selectedHidden ? "Show" : "Hide"}
          </button>
        ) : null}
        {onFitSelected ? (
          <button
            type="button"
            className="viewer-tool"
            data-testid="review-desk-fit-selected"
            disabled={!selectedLabel || rebuilding}
            onClick={onFitSelected}
          >
            Fit
          </button>
        ) : null}
        {gingivaSurfaceAvailable && onGingivaSurfaceMode ? (
          <div className="gingiva-surface-ab" role="group" aria-label="Gingiva surface comparison">
            <span className="gingiva-surface-ab__label">Gingiva</span>
            <button
              type="button"
              className={`viewer-tool ${gingivaSurfaceMode === "existing" ? "is-active" : ""}`}
              data-testid="gingiva-surface-existing"
              aria-pressed={gingivaSurfaceMode === "existing"}
              onClick={() => onGingivaSurfaceMode("existing")}
              title="Show the current combined source-scan gingiva display."
            >
              Scan
            </button>
            <button
              type="button"
              className={`viewer-tool ${gingivaSurfaceMode === "independent_observed" ? "is-active" : ""}`}
              data-testid="gingiva-surface-independent"
              aria-pressed={gingivaSurfaceMode === "independent_observed"}
              onClick={() => onGingivaSurfaceMode("independent_observed")}
              title="Show a separate presentation mesh copied only from observed gingiva-labelled scan faces."
            >
              Observed
            </button>
            <button
              type="button"
              className={`viewer-tool ${gingivaSurfaceMode === "designed" ? "is-active" : ""}`}
              data-testid="gingiva-surface-designed"
              aria-pressed={gingivaSurfaceMode === "designed"}
              onClick={() => onGingivaSurfaceMode("designed")}
              title="Generate and show the separate collar and papilla proposal."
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
              onClick={() => onGingivaSurfaceMode("combined")}
              title="Show observed gingiva and the design proposal together."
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
                  title="Keep this derived preview visible. It does not approve clinical anatomy."
                >
                  Keep preview
                </button>
                <button
                  type="button"
                  className="viewer-tool"
                  data-testid="gingiva-design-discard-preview"
                  onClick={() => onGingivaSurfaceMode("existing")}
                  title="Hide the proposal from this view without changing source geometry."
                >
                  Discard
                </button>
              </>
            ) : null}
            <small data-testid="gingiva-surface-summary" title={gingivaSurfaceSummary ?? undefined}>
              {gingivaSurfaceSummary}
            </small>
          </div>
        ) : null}

        {doctor ? (
          <details className="segmentation-review-more" data-testid="review-desk-more">
            <summary>More</summary>
            <div className="segmentation-review-more-tools">{advancedControls}</div>
          </details>
        ) : (
          advancedControls
        )}

        {!doctor && onToggleExperienceMode ? (
          <button
            type="button"
            className={`viewer-tool ${experienceMode === "technical" ? "is-active" : ""}`}
            data-testid="experience-mode-toggle-desk"
            onClick={onToggleExperienceMode}
            title="Doctor Mode hides engineering details. Technical Mode reveals them."
          >
            Doctor
          </button>
        ) : null}
      </div>
      {rebuilding ? (
        <div className="segmentation-review-desk-rebuild" data-testid="reconstruction-rebuilding">
          <strong>{doctorProgressTitle(reconstructionPhase)}</strong>
          <p>
            {reconstructionMessage
              ? doctorizeLabel(reconstructionMessage)
              : reconstructionPhase === "BASE_BUILDING"
                ? "Updating the presentation model. Please wait."
                : "Updating teeth and gums. Please wait."}
          </p>
          <progress data-testid="reconstruction-progress" />
        </div>
      ) : null}
      {reconstructionPhase === "FAILED" ? (
        <div className="segmentation-review-desk-rebuild is-failed" data-testid="reconstruction-failed">
          <strong>Update could not finish</strong>
          <p>
            {reconstructionMessage
              ? doctorizeLabel(reconstructionMessage)
              : "Your previous model is unchanged."}
          </p>
        </div>
      ) : null}
      {doctor ? null : (
        <p className="segmentation-review-desk-chip is-muted" data-testid="boundary-editing-state">
          Boundary editing: {doctorStatusLabel(boundaryEditingState)}
          {boundaryEditingState === "NOT_AVAILABLE" && boundaryEditingReason
            ? ` — ${doctorizeLabel(boundaryEditingReason)}`
            : null}
        </p>
      )}
      {experienceMode === "technical" ? (
        <details className="segmentation-review-desk-technical" open data-testid="review-desk-technical">
          <summary>Technical details</summary>
          <p>{model.whatHappened}</p>
          {model.confidenceLabel ? <p>Confidence: {model.confidenceLabel}</p> : null}
          {model.instanceCountLabel ? <p>Instances: {model.instanceCountLabel}</p> : null}
          {model.unresolvedIdentityLabel ? <p>{model.unresolvedIdentityLabel}</p> : null}
          <p>
            Upper {upperCount} · Lower {lowerCount} · Total {total}
          </p>
          <p data-testid="reconstruction-phase-technical">Reconstruction phase: {reconstructionPhase}</p>
          <p data-testid="face-map-technical">
            Face map is source-backed. FDI is never inferred from instance index.
          </p>
          <p data-testid="segmentation-label-view-technical">
            Segmentation view:{" "}
            {segmentationLabelView === "original" ? "MODEL_PREDICTION" : "SEGMENTATION_DERIVED_REFINEMENT"}
          </p>
          <p data-testid="boundary-editing-state">
            Boundary editing: {boundaryEditingState}
            {boundaryEditingReason ? ` — ${boundaryEditingReason}` : null}
          </p>
          {refinementTechnicalNote ? (
            <p data-testid="refinement-technical">{refinementTechnicalNote}</p>
          ) : null}
          {presentationBaseTechnicalNote ? (
            <p data-testid="presentation-base-technical">{presentationBaseTechnicalNote}</p>
          ) : null}
        </details>
      ) : null}
    </div>
  );
}
