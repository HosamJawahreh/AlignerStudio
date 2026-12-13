/**
 * FV-04 world gizmo, engineering bounds, and per-tooth group delta.
 * Clinical frames, FDI, and clinical limits are not created here.
 */

import type { MovementSummary } from "../review/types";
import { cloneMovement } from "../review/editing";

export interface EngineeringFrame {
  lateral_axis: readonly [number, number, number];
  anterior_axis: readonly [number, number, number];
  vertical_axis: readonly [number, number, number];
}

export interface GeometricBounds {
  maxAbsTranslation: number | null;
  maxAbsRotationDegrees: number | null;
  override: boolean;
}

export interface GizmoMeshData {
  presentationOnly?: boolean;
  geometryClass?: string;
}

export interface WorldGizmoMovement {
  movement: MovementSummary;
  coordinateSpace: "world" | "engineering_local";
  clinical: false;
  clinicalFrame: false;
}

export interface ConstraintDecision {
  accepted: boolean;
  status: "not_configured" | "configured" | "violating";
  reason: string | null;
  override: boolean;
  clinical: false;
  exceeded: string[];
}

export interface GroupTooth {
  toothKey: string;
  movement: MovementSummary;
  hasSurface: boolean;
  presentationOnly: boolean;
}

export interface GroupEdit {
  toothKey: string;
  movement: MovementSummary;
}

export interface GroupPlan {
  edits: GroupEdit[];
  refused: Array<{ toothKey: string; reason: string }>;
  clinical: false;
  coordinateSpace: "world";
}

const TRANSLATION_FIELDS = [
  "translationX",
  "translationY",
  "translationZ",
  "intrusion",
  "extrusion",
] as const;
const ROTATION_FIELDS = ["rotation", "tip", "torque", "angulation"] as const;
const EPSILON = 1e-9;

function dot(vector: readonly [number, number, number], axis: readonly [number, number, number]): number {
  return vector[0] * axis[0] + vector[1] * axis[1] + vector[2] * axis[2];
}

export function gizmoAttachAllowed(userData: GizmoMeshData | null | undefined): boolean {
  if (!userData || userData.presentationOnly) return false;
  return userData.geometryClass === "PLANNED_MESH" || userData.geometryClass === "DERIVED_GEOMETRY";
}

export function worldGizmoToMovement(input: {
  worldTranslation: readonly [number, number, number];
  worldYawDegrees: number;
  draft: MovementSummary;
  frame: EngineeringFrame | null;
  clinicalFrameValidated?: boolean;
}): WorldGizmoMovement {
  const clinicalFrameValidated = input.clinicalFrameValidated === true;
  const frame = input.frame;
  const translation = frame
    ? {
        translationX: dot(input.worldTranslation, frame.lateral_axis),
        translationY: dot(input.worldTranslation, frame.anterior_axis),
        translationZ: dot(input.worldTranslation, frame.vertical_axis),
      }
    : {
        translationX: input.worldTranslation[0],
        translationY: input.worldTranslation[1],
        translationZ: input.worldTranslation[2],
      };
  return {
    movement: {
      ...cloneMovement(input.draft),
      ...translation,
      rotation: input.worldYawDegrees,
      tip: input.draft.tip,
      torque: input.draft.torque,
      angulation: input.draft.angulation ?? 0,
      intrusion: input.draft.intrusion,
      extrusion: input.draft.extrusion,
    },
    coordinateSpace: frame ? "engineering_local" : "world",
    clinical: false,
    clinicalFrame: clinicalFrameValidated && false,
  };
}

export function recoverWorldTranslation(
  movement: MovementSummary,
  frame: EngineeringFrame,
): [number, number, number] {
  const local = [movement.translationX, movement.translationY, movement.translationZ];
  const axes = [frame.lateral_axis, frame.anterior_axis, frame.vertical_axis];
  return [0, 1, 2].map((axis) =>
    local[0] * axes[0][axis] + local[1] * axes[1][axis] + local[2] * axes[2][axis],
  ) as [number, number, number];
}

export function decideGeometricMovement(
  movement: MovementSummary,
  bounds: GeometricBounds | null | undefined,
): ConstraintDecision {
  if (
    !bounds ||
    (bounds.maxAbsTranslation == null && bounds.maxAbsRotationDegrees == null)
  ) {
    return {
      accepted: true,
      status: "not_configured",
      reason: null,
      override: false,
      clinical: false,
      exceeded: [],
    };
  }
  const exceeded: string[] = [];
  if (bounds.maxAbsTranslation != null) {
    for (const field of TRANSLATION_FIELDS) {
      if (Math.abs(movement[field] ?? 0) > bounds.maxAbsTranslation + EPSILON) exceeded.push(field);
    }
  }
  if (bounds.maxAbsRotationDegrees != null) {
    for (const field of ROTATION_FIELDS) {
      if (Math.abs(movement[field] ?? 0) > bounds.maxAbsRotationDegrees + EPSILON) exceeded.push(field);
    }
  }
  if (exceeded.length === 0) {
    return {
      accepted: true,
      status: "configured",
      reason: null,
      override: false,
      clinical: false,
      exceeded: [],
    };
  }
  if (bounds.override) {
    return {
      accepted: true,
      status: "violating",
      reason: `Engineering override recorded for ${exceeded.join(", ")}. Not a clinical exception.`,
      override: true,
      clinical: false,
      exceeded,
    };
  }
  return {
    accepted: false,
    status: "violating",
    reason: `Engineering limit exceeded (${exceeded.join(", ")}). Not a clinical constraint.`,
    override: false,
    clinical: false,
    exceeded,
  };
}

export function planGroupWorldDelta(
  members: readonly GroupTooth[],
  delta: Pick<MovementSummary, "translationX" | "translationY" | "translationZ" | "rotation">,
  bounds: GeometricBounds | null | undefined,
): GroupPlan {
  const refused: GroupPlan["refused"] = [];
  const eligible: GroupEdit[] = [];
  for (const member of members) {
    if (member.presentationOnly) {
      refused.push({ toothKey: member.toothKey, reason: "presentation_geometry_excluded" });
      continue;
    }
    if (!member.hasSurface) {
      refused.push({ toothKey: member.toothKey, reason: "surface_geometry_absent" });
      continue;
    }
    if (member.movement.locked) {
      refused.push({
        toothKey: member.toothKey,
        reason: `Tooth ${member.toothKey} is locked; unlock before changing movement`,
      });
      continue;
    }
    if (member.movement.excluded) {
      refused.push({
        toothKey: member.toothKey,
        reason: `Tooth ${member.toothKey} is excluded; include before changing movement`,
      });
      continue;
    }
    const movement = cloneMovement(member.movement);
    movement.translationX += delta.translationX;
    movement.translationY += delta.translationY;
    movement.translationZ += delta.translationZ;
    movement.rotation += delta.rotation;
    eligible.push({ toothKey: member.toothKey, movement });
  }
  const violations = eligible.flatMap((edit) => {
    const decision = decideGeometricMovement(edit.movement, bounds);
    return decision.accepted ? [] : [{ toothKey: edit.toothKey, reason: decision.reason ?? "violating" }];
  });
  if (violations.length > 0) {
    return {
      edits: [],
      refused: [...refused, ...violations],
      clinical: false,
      coordinateSpace: "world",
    };
  }
  return { edits: eligible, refused, clinical: false, coordinateSpace: "world" };
}
