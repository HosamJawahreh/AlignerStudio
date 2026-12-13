/**
 * UX-4 — Staging presentation helpers (session ReviewBundle derived).
 * No clinical claims. Uses existing movement/rate/accumulated fields only.
 */

import type {
  MovementSummary,
  ReviewIPRSite,
  ReviewAttachmentSite,
  ReviewStage,
  ReviewToothMesh,
  SmartStagingPayload,
} from "../review/types";
import { reviewToothKey } from "../viewer/toothKey";

export type StagingDeskMode = "simple" | "advanced";
export type StagingMetricDimension = "translation" | "rotation";

export function translationMagnitude(m: MovementSummary | null | undefined): number {
  if (!m) return 0;
  return Math.hypot(m.translationX ?? 0, m.translationY ?? 0, m.translationZ ?? 0);
}

export function rotationMagnitude(m: MovementSummary | null | undefined): number {
  if (!m) return 0;
  return Math.hypot(m.rotation ?? 0, m.tip ?? 0, m.torque ?? 0, m.angulation ?? 0);
}

export function toothIsMovingAtStage(tooth: ReviewToothMesh, eps = 0.01): boolean {
  const rate = tooth.rate ?? null;
  return translationMagnitude(rate) > eps || rotationMagnitude(rate) > eps;
}

export interface StageArchActivity {
  upperMoving: number;
  lowerMoving: number;
  upperTotal: number;
  lowerTotal: number;
  upperLabel: "moving" | "stable" | "empty";
  lowerLabel: "moving" | "stable" | "empty";
}

export function buildStageArchActivity(stage: ReviewStage | null | undefined): StageArchActivity {
  const teeth = stage?.teeth ?? [];
  let upperMoving = 0;
  let lowerMoving = 0;
  let upperTotal = 0;
  let lowerTotal = 0;
  for (const tooth of teeth) {
    if (tooth.arch === "upper") {
      upperTotal += 1;
      if (toothIsMovingAtStage(tooth)) upperMoving += 1;
    } else if (tooth.arch === "lower") {
      lowerTotal += 1;
      if (toothIsMovingAtStage(tooth)) lowerMoving += 1;
    }
  }
  return {
    upperMoving,
    lowerMoving,
    upperTotal,
    lowerTotal,
    upperLabel: upperTotal === 0 ? "empty" : upperMoving > 0 ? "moving" : "stable",
    lowerLabel: lowerTotal === 0 ? "empty" : lowerMoving > 0 ? "moving" : "stable",
  };
}

export interface StageMicroMovement {
  toothKey: string;
  displayReady: boolean;
  stageIndex: number;
  cumulativeTranslation: number;
  cumulativeRotation: number;
  deltaTranslation: number;
  deltaRotation: number;
  translationBar: number; // 0..1 relative to max cumulative in path
  rotationBar: number;
}

export function buildStageMicroMovement(
  stages: readonly ReviewStage[],
  stageIndex: number,
  toothKey: string | null,
): StageMicroMovement | null {
  if (!toothKey || !stages.length) return null;
  const stage = stages[stageIndex];
  if (!stage) return null;
  const tooth = stage.teeth.find((t) => reviewToothKey(t) === toothKey);
  if (!tooth) return null;

  let maxT = 0;
  let maxR = 0;
  for (const s of stages) {
    const t = s.teeth.find((x) => reviewToothKey(x) === toothKey);
    if (!t) continue;
    maxT = Math.max(maxT, translationMagnitude(t.accumulated ?? t.movement));
    maxR = Math.max(maxR, rotationMagnitude(t.accumulated ?? t.movement));
  }

  const cumT = translationMagnitude(tooth.accumulated ?? tooth.movement);
  const cumR = rotationMagnitude(tooth.accumulated ?? tooth.movement);
  const dT = translationMagnitude(tooth.rate);
  const dR = rotationMagnitude(tooth.rate);

  return {
    toothKey,
    displayReady: true,
    stageIndex,
    cumulativeTranslation: cumT,
    cumulativeRotation: cumR,
    deltaTranslation: dT,
    deltaRotation: dR,
    translationBar: maxT > 1e-9 ? Math.min(1, cumT / maxT) : 0,
    rotationBar: maxR > 1e-9 ? Math.min(1, cumR / maxR) : 0,
  };
}

export interface StageMarkerModel {
  stageIndex: number;
  hasMovement: boolean;
  hasIpr: boolean;
  hasAttachment: boolean;
  hasContact: boolean;
  hasOverlap: boolean;
  hasValidationFinding: boolean;
  isStale: boolean;
  label: string;
  accessibleLabel: string;
}

export function buildStageMarkers(
  stages: readonly ReviewStage[],
  options: {
    iprSites?: readonly ReviewIPRSite[];
    attachmentSites?: readonly ReviewAttachmentSite[];
    stale?: boolean;
  } = {},
): StageMarkerModel[] {
  const ipr = new Set(
    (options.iprSites ?? [])
      .map((s) => s.stage)
      .filter((n): n is number => n != null && Number.isFinite(n)),
  );
  const att = new Set(
    (options.attachmentSites ?? [])
      .map((s) => s.stage)
      .filter((n): n is number => n != null && Number.isFinite(n)),
  );
  const count = stages.length;
  return stages.map((stage) => {
    const hasMovement = stage.teeth.some((t) => toothIsMovingAtStage(t));
    const hasIpr = ipr.has(stage.index);
    const hasAttachment = att.has(stage.index);
    const hasOverlap = (stage.collisionCount ?? 0) > 0;
    const hasContact = (stage.contactCount ?? 0) > 0 || (stage.proximityCount ?? 0) > 0;
    const hasValidationFinding =
      stage.validationStatus === "error" ||
      stage.validationStatus === "warning" ||
      Boolean(stage.validationFindings?.length);
    const name =
      stage.index === 0 ? "INITIAL" : stage.index === count - 1 ? "FINAL" : `Stage ${stage.index}`;
    const parts = [
      name,
      hasMovement ? "movement" : null,
      hasIpr ? "IPR record" : null,
      hasAttachment ? "attachment record" : null,
      hasOverlap ? "geometric overlap" : null,
      hasContact ? "geometric contact/clearance flag" : null,
      hasValidationFinding ? "validation finding" : null,
      options.stale ? "staging stale relative to setup" : null,
    ].filter(Boolean);
    return {
      stageIndex: stage.index,
      hasMovement,
      hasIpr,
      hasAttachment,
      hasContact,
      hasOverlap,
      hasValidationFinding,
      isStale: Boolean(options.stale),
      label: name,
      accessibleLabel: parts.join(", "),
    };
  });
}

export interface StagingContextualSummary {
  stageLabel: string;
  stagePosition: string;
  upper: string;
  lower: string;
  contacts: number;
  overlaps: number;
  ipr: number;
  findings: number;
  freshness: string;
  stale: boolean;
}

export function buildStagingContextualSummary(
  stages: readonly ReviewStage[],
  stageIndex: number,
  options: {
    iprSites?: readonly ReviewIPRSite[];
    smartStaging?: SmartStagingPayload | null;
  } = {},
): StagingContextualSummary {
  const stage = stages[stageIndex];
  const activity = buildStageArchActivity(stage);
  const freshness =
    options.smartStaging?.meta?.freshness ?? options.smartStaging?.freshness ?? "unavailable";
  const stale = freshness === "stale";
  const iprAtStage = (options.iprSites ?? []).filter((s) => s.stage === stageIndex).length;
  const findings =
    (stage?.validationFindings?.length ?? 0) +
    (stage?.validationStatus === "error" || stage?.validationStatus === "warning" ? 1 : 0);
  const name =
    !stage
      ? `Stage ${stageIndex}`
      : stage.index === 0
        ? "INITIAL"
        : stage.index === stages.length - 1
          ? "FINAL"
          : stage.label ?? `Stage ${stage.index}`;
  return {
    stageLabel: name,
    stagePosition: `${stageIndex + 1} / ${Math.max(stages.length, 1)}`,
    upper: activity.upperLabel,
    lower: activity.lowerLabel,
    contacts: stage?.contactCount ?? 0,
    overlaps: stage?.collisionCount ?? 0,
    ipr: iprAtStage,
    findings,
    freshness,
    stale,
  };
}

/** Waypoints/goals are not persisted by the session engine. */
export function waypointCapability(): {
  available: false;
  state: "NOT_AVAILABLE";
  reason: string;
} {
  return {
    available: false,
    state: "NOT_AVAILABLE",
    reason:
      "Doctor-authored intermediate waypoints are not persisted by the current staging engine. Final target and linear stages only.",
  };
}

export function passiveStageCapability(): {
  available: false;
  state: "NOT_AVAILABLE";
  reason: string;
} {
  return {
    available: false,
    state: "NOT_AVAILABLE",
    reason:
      "Passive aligner stages are not a first-class contract. Zero stage-delta is derived display only.",
  };
}

export function stagingParametersCapability(smartStaging?: SmartStagingPayload | null): {
  stageCount: number | null;
  mode: string | null;
  movementLimits: "NOT_AVAILABLE";
  algorithm: string | null;
} {
  const meta = smartStaging?.meta;
  return {
    stageCount: meta?.stage_count ?? smartStaging?.stage_count ?? null,
    mode: null,
    movementLimits: "NOT_AVAILABLE",
    algorithm: meta ? `${meta.algorithm_name} @ ${meta.algorithm_version}` : null,
  };
}
