/**
 * UX-4 — Staging desk layers above the timeline (micro movement + arch summary).
 */

import type { ReviewStage } from "../review/types";
import {
  buildStageArchActivity,
  buildStageMicroMovement,
  passiveStageCapability,
  type StagingMetricDimension,
  waypointCapability,
} from "./stagingPresentation";
import { doctorModeToothLabel, type PresentationToothLabel } from "./presentationLayer";

export interface StagingMovementLayerProps {
  stages: readonly ReviewStage[];
  stageIndex: number;
  selectedToothKey: string | null;
  displayLabel: string;
  metric: StagingMetricDimension;
  onMetricChange: (metric: StagingMetricDimension) => void;
  experienceMode: "doctor" | "technical";
}

export function StagingMovementLayer({
  stages,
  stageIndex,
  selectedToothKey,
  displayLabel,
  metric,
  onMetricChange,
}: StagingMovementLayerProps): JSX.Element {
  const micro = buildStageMicroMovement(stages, stageIndex, selectedToothKey);
  if (!selectedToothKey || !micro) {
    return (
      <section className="staging-movement-layer" data-testid="staging-movement-layer">
        <span className="eyebrow">Movement</span>
        <p className="setup-tool-note">Select a tooth to inspect stage movement.</p>
      </section>
    );
  }
  return (
    <section className="staging-movement-layer" data-testid="staging-movement-layer">
      <div className="staging-movement-header">
        <div>
          <span className="eyebrow">Movement</span>
          <strong data-testid="staging-micro-tooth">{displayLabel}</strong>
          <small data-testid="staging-micro-stage">Stage {stageIndex}</small>
        </div>
        <div className="dental-cad-surface-toggle" role="group" aria-label="Movement dimension">
          <button
            type="button"
            className={metric === "translation" ? "is-active" : ""}
            data-testid="staging-metric-translation"
            aria-pressed={metric === "translation"}
            onClick={() => onMetricChange("translation")}
          >
            Translation
          </button>
          <button
            type="button"
            className={metric === "rotation" ? "is-active" : ""}
            data-testid="staging-metric-rotation"
            aria-pressed={metric === "rotation"}
            onClick={() => onMetricChange("rotation")}
          >
            Rotation
          </button>
        </div>
      </div>
      <div className="staging-micro-bars">
        <div className="staging-micro-row" data-testid="staging-micro-translation">
          <span>Translation</span>
          <div className="staging-bar-track" aria-hidden="true">
            <div className="staging-bar-fill" style={{ width: `${micro.translationBar * 100}%` }} />
          </div>
          <strong>{micro.cumulativeTranslation.toFixed(2)} mm</strong>
        </div>
        <div className="staging-micro-row" data-testid="staging-micro-rotation">
          <span>Rotation</span>
          <div className="staging-bar-track" aria-hidden="true">
            <div className="staging-bar-fill" style={{ width: `${micro.rotationBar * 100}%` }} />
          </div>
          <strong>{micro.cumulativeRotation.toFixed(1)}°</strong>
        </div>
        <div className="staging-micro-delta" data-testid="staging-micro-delta">
          Stage delta +{micro.deltaTranslation.toFixed(2)} mm / +{micro.deltaRotation.toFixed(1)}°
        </div>
      </div>
    </section>
  );
}

export interface StagingArchSummaryProps {
  stage: ReviewStage | null;
  labels: readonly PresentationToothLabel[];
  selectedKeys: readonly string[];
  experienceMode: "doctor" | "technical";
  onSelectTooth: (toothRef: string) => void;
}

export function StagingArchSummary({
  stage,
  labels,
  selectedKeys,
  experienceMode,
  onSelectTooth,
}: StagingArchSummaryProps): JSX.Element {
  const activity = buildStageArchActivity(stage);
  const byRef = new Map((stage?.teeth ?? []).map((t) => [t.toothRef ?? `instance:${t.instanceId}`, t]));
  return (
    <section className="staging-arch-summary" data-testid="staging-arch-summary">
      <div className="staging-arch-header">
        <span className="eyebrow">Arch activity</span>
        <small data-testid="staging-arch-upper">
          Upper {activity.upperLabel}
          {activity.upperTotal ? ` · ${activity.upperMoving}/${activity.upperTotal}` : ""}
        </small>
        <small data-testid="staging-arch-lower">
          Lower {activity.lowerLabel}
          {activity.lowerTotal ? ` · ${activity.lowerMoving}/${activity.lowerTotal}` : ""}
        </small>
      </div>
      <div className="staging-arch-chips">
        {labels.map((entry) => {
          const tooth = byRef.get(entry.toothRef);
          if (!tooth) return null;
          const moving =
            Math.hypot(
              tooth.rate?.translationX ?? 0,
              tooth.rate?.translationY ?? 0,
              tooth.rate?.translationZ ?? 0,
            ) > 0.01 ||
            Math.hypot(tooth.rate?.rotation ?? 0, tooth.rate?.tip ?? 0, tooth.rate?.torque ?? 0) > 0.01;
          if (!moving) return null;
          const label =
            experienceMode === "technical" ? entry.technicalLabel : doctorModeToothLabel(entry);
          const selected = selectedKeys.includes(entry.toothRef);
          return (
            <button
              key={entry.toothRef}
              type="button"
              className={`staging-arch-chip${selected ? " is-selected" : ""}`}
              data-testid={`staging-active-${entry.toothRef}`}
              onClick={() => onSelectTooth(entry.toothRef)}
            >
              {label}
            </button>
          );
        })}
        {!activity.upperMoving && !activity.lowerMoving ? (
          <small className="setup-tool-note">No teeth moving at this stage.</small>
        ) : null}
      </div>
    </section>
  );
}

export function StagingCapabilityNotes(): JSX.Element {
  const wp = waypointCapability();
  const passive = passiveStageCapability();
  return (
    <details className="staging-capability-notes" data-testid="staging-capability-notes">
      <summary>Goals / waypoints / passive</summary>
      <p data-testid="waypoint-status">
        Goals/waypoints: {wp.state}. {wp.reason}
      </p>
      <p data-testid="passive-status">
        Passive stages: {passive.state}. {passive.reason}
      </p>
    </details>
  );
}
