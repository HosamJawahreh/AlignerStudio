import type { ReviewIPRSite, ReviewStage, SmartStagingPayload } from "../review/types";
import {
  buildStageMarkers,
  buildStagingContextualSummary,
  stagingParametersCapability,
  type StageMarkerModel,
} from "../workspace/stagingPresentation";

export interface StageTimelineMarkers {
  /** Stage indices with IPR sites. */
  iprStages?: ReadonlySet<number>;
  /** Stage indices with attachment sites. */
  attachmentStages?: ReadonlySet<number>;
}

export interface StageTimelineEventHandlers {
  onIprMarker?: (stageIndex: number) => void;
  onAttachmentMarker?: (stageIndex: number) => void;
  onContactMarker?: (stageIndex: number) => void;
}

interface StageTimelineProps {
  stages: readonly ReviewStage[];
  selectedIndex: number;
  isPlaying: boolean;
  onSelect: (index: number) => void;
  onPrevious: () => void;
  onNext: () => void;
  onTogglePlay: () => void;
  markers?: StageTimelineMarkers | null;
  /** Honest staging relationship note (e.g. linear derived from final target). */
  relationshipNote?: string | null;
  smartStaging?: SmartStagingPayload | null;
  iprSites?: readonly ReviewIPRSite[];
  iprSiteCountByStage?: ReadonlyMap<number, number>;
  onRegenerate?: () => void;
  stagingMode?: "simple" | "advanced";
  onStagingModeChange?: (mode: "simple" | "advanced") => void;
  historyVersions?: readonly { id: string; summary: string; when?: string }[];
  onRestoreVersion?: (id: string) => void;
  eventHandlers?: StageTimelineEventHandlers | null;
  children?: React.ReactNode;
}

function stageLabel(stage: ReviewStage, count: number): string {
  if (stage.label) return stage.label;
  if (stage.index === 0) return "INITIAL";
  if (stage.index === count - 1) return "FINAL";
  return `${stage.index}`;
}

function markerGlyphs(m: StageMarkerModel): string {
  const parts: string[] = [];
  if (m.hasMovement) parts.push("→");
  if (m.hasOverlap) parts.push("●");
  if (m.hasContact) parts.push("◇");
  if (m.hasIpr) parts.push("I");
  if (m.hasAttachment) parts.push("A");
  if (m.hasValidationFinding) parts.push("!");
  if (m.isStale) parts.push("~");
  return parts.length ? parts.join("") : "·";
}

export function StageTimeline({
  stages,
  selectedIndex,
  isPlaying,
  onSelect,
  onPrevious,
  onNext,
  onTogglePlay,
  markers = null,
  relationshipNote = null,
  smartStaging = null,
  iprSites = [],
  onRegenerate,
  stagingMode = "simple",
  onStagingModeChange,
  historyVersions = [],
  onRestoreVersion,
  eventHandlers = null,
  children = null,
}: StageTimelineProps): JSX.Element {
  const freshness =
    smartStaging?.meta?.freshness ?? smartStaging?.freshness ?? "unavailable";
  const stale = freshness === "stale";
  const summary = buildStagingContextualSummary(stages, selectedIndex, {
    smartStaging,
    iprSites,
  });
  const markerModels = buildStageMarkers(stages, { stale, iprSites }).map((model) => {
    const hasIpr = markers?.iprStages?.has(model.stageIndex) ?? false;
    const hasAttachment = markers?.attachmentStages?.has(model.stageIndex) ?? false;
    const next = { ...model, hasIpr, hasAttachment };
    next.accessibleLabel = [
      next.label,
      next.hasMovement ? "movement" : null,
      hasIpr ? "IPR record" : null,
      hasAttachment ? "attachment record" : null,
      next.hasOverlap ? "geometric overlap" : null,
      next.hasContact ? "geometric contact" : null,
      next.hasValidationFinding ? "validation finding" : null,
      stale ? "staging stale" : null,
    ]
      .filter(Boolean)
      .join(", ");
    return next;
  });

  const params = stagingParametersCapability(smartStaging);
  const max = Math.max(stages.length - 1, 0);

  return (
    <section
      className={`timeline-panel setup-cad-timeline staging-desk-timeline is-${stagingMode}`}
      aria-label="Treatment stage timeline"
      data-testid="stage-timeline"
      data-stale={stale ? "true" : "false"}
    >
      <div className="timeline-heading">
        <div>
          <span className="eyebrow">Staging</span>
          <h2 data-testid="timeline-current-label">{summary.stageLabel}</h2>
          <small data-testid="timeline-stage-count">{summary.stagePosition}</small>
        </div>
        <div className="timeline-actions">
          {onStagingModeChange ? (
            <div className="dental-cad-surface-toggle" role="group" aria-label="Staging mode">
              <button
                type="button"
                className={stagingMode === "simple" ? "is-active" : ""}
                data-testid="staging-mode-simple"
                aria-pressed={stagingMode === "simple"}
                onClick={() => onStagingModeChange("simple")}
              >
                Simple
              </button>
              <button
                type="button"
                className={stagingMode === "advanced" ? "is-active" : ""}
                data-testid="staging-mode-advanced"
                aria-pressed={stagingMode === "advanced"}
                onClick={() => onStagingModeChange("advanced")}
              >
                Advanced
              </button>
            </div>
          ) : null}
          <button
            className="icon-button"
            onClick={onPrevious}
            disabled={selectedIndex === 0}
            aria-label="Previous stage"
            data-testid="timeline-prev"
          >
            ‹
          </button>
          <button
            className="play-button"
            onClick={onTogglePlay}
            aria-label={isPlaying ? "Pause stages" : "Play stages"}
            data-testid="timeline-play"
          >
            {isPlaying ? "Ⅱ" : "▶"}
          </button>
          <button
            className="icon-button"
            onClick={onNext}
            disabled={selectedIndex === stages.length - 1}
            aria-label="Next stage"
            data-testid="timeline-next"
          >
            ›
          </button>
        </div>
      </div>

      <div className="timeline-context-summary" data-testid="timeline-context-summary">
        <span>Upper: {summary.upper}</span>
        <span>Lower: {summary.lower}</span>
        <span>Contacts: {summary.contacts}</span>
        <span>Overlap: {summary.overlaps}</span>
        <span>IPR: {summary.ipr}</span>
        <span>Findings: {summary.findings}</span>
      </div>

      {stale ? (
        <div className="timeline-stale-banner" data-testid="timeline-stale-banner">
          <strong>STALE</strong>
          <span>Staging no longer matches the current setup.</span>
          {onRegenerate ? (
            <button type="button" className="secondary-button" data-testid="timeline-recompute" onClick={onRegenerate}>
              Recompute
            </button>
          ) : null}
        </div>
      ) : null}

      {children}

      <div className="timeline-scrub" data-testid="timeline-scrub">
        <input
          className="stage-slider"
          type="range"
          min={0}
          max={max}
          step={1}
          value={selectedIndex}
          onChange={(event) => onSelect(Number(event.target.value))}
          aria-label="Stage playhead"
          data-testid="timeline-slider"
        />
        <div className="timeline-scrub-ticks" aria-hidden="true">
          {stages.map((stage) => (
            <span
              key={stage.stageId}
              className={stage.index === selectedIndex ? "is-current" : ""}
              style={{ left: max === 0 ? "0%" : `${(stage.index / max) * 100}%` }}
            />
          ))}
        </div>
      </div>

      <div className="stage-markers" data-testid="timeline-markers" role="list">
        {markerModels.map((model) => {
          const stage = stages[model.stageIndex]!;
          const isFinal = model.stageIndex === stages.length - 1;
          const isInitial = model.stageIndex === 0;
          return (
            <button
              className={`stage-marker ${model.stageIndex === selectedIndex ? "is-selected" : ""} ${isFinal ? "is-final" : ""} ${isInitial ? "is-initial" : ""}`}
              key={stage.stageId}
              role="listitem"
              onClick={() => onSelect(model.stageIndex)}
              data-testid={`timeline-marker-${model.stageIndex}`}
              data-collision={model.hasOverlap ? "true" : "false"}
              data-ipr={model.hasIpr ? "true" : "false"}
              data-attachment={model.hasAttachment ? "true" : "false"}
              title={model.accessibleLabel}
              aria-label={model.accessibleLabel}
            >
              <span>{stageLabel(stage, stages.length)}</span>
              <small className="stage-marker-flags" aria-hidden="true">
                {markerGlyphs(model)}
              </small>
            </button>
          );
        })}
      </div>

      {stagingMode === "advanced" ? (
        <div className="timeline-marker-actions" data-testid="timeline-marker-actions">
          <button
            type="button"
            className="setup-tool-chip"
            disabled={!markers?.iprStages?.has(selectedIndex)}
            data-testid="timeline-focus-ipr"
            onClick={() => eventHandlers?.onIprMarker?.(selectedIndex)}
          >
            IPR
          </button>
          <button
            type="button"
            className="setup-tool-chip"
            disabled={!markers?.attachmentStages?.has(selectedIndex)}
            data-testid="timeline-focus-attachment"
            onClick={() => eventHandlers?.onAttachmentMarker?.(selectedIndex)}
          >
            Attachment
          </button>
          <button
            type="button"
            className="setup-tool-chip"
            disabled={(stages[selectedIndex]?.contactCount ?? 0) + (stages[selectedIndex]?.collisionCount ?? 0) === 0}
            data-testid="timeline-focus-contact"
            onClick={() => eventHandlers?.onContactMarker?.(selectedIndex)}
          >
            Contact
          </button>
        </div>
      ) : null}

      {stagingMode === "advanced" ? (
        <details className="timeline-settings" data-testid="staging-settings">
          <summary>Staging settings</summary>
          <div className="cad-stat-row">
            <span>Stage count</span>
            <strong>{params.stageCount ?? "—"}</strong>
          </div>
          <div className="cad-stat-row">
            <span>Movement limits</span>
            <strong data-testid="staging-limits-unavailable">Movement limits unavailable</strong>
          </div>
          <div className="cad-stat-row">
            <span>Algorithm</span>
            <strong>{params.algorithm ?? "linear_progress_interpolation"}</strong>
          </div>
        </details>
      ) : null}

      {historyVersions.length > 0 ? (
        <details className="timeline-history" data-testid="staging-history">
          <summary>Version history</summary>
          <ul>
            {historyVersions.map((v) => (
              <li key={v.id}>
                <span>{v.summary}</span>
                {v.when ? <small> · {v.when}</small> : null}
                {onRestoreVersion ? (
                  <button type="button" data-testid={`staging-restore-${v.id}`} onClick={() => onRestoreVersion(v.id)}>
                    Restore
                  </button>
                ) : null}
              </li>
            ))}
          </ul>
        </details>
      ) : null}

      {relationshipNote ? (
        <p className="timeline-relationship" data-testid="timeline-relationship">
          {relationshipNote}
        </p>
      ) : null}
    </section>
  );
}
