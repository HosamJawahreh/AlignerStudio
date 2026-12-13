/**
 * Tooth-frame movement increments for the numeric inspector nudges and the gizmo.
 *
 * Everything here is expressed in the CURRENT tooth frame `R·F` of the server pose
 * (blueprint §5.5, §9.4, §9.5): an increment is a unit quaternion plus a translation in
 * that frame, applied by the server about the current pivot `c + t`. The client never
 * derives clinical DOFs; the inspector shows the server's derived view only.
 *
 * DOF axes and signs follow clinical-dof/1 (`domain/tooth_pose/clinical_dofs.py`):
 * `t = F·[m·mesial, facial, extrusion]`, `R_local = Rz(s·m·rotation)·Ry(m·tip)·Rx(−torque)`.
 */

import {
  composeIncrement,
  frameIncrementToWorld,
  quaternionToMatrix,
  type Mat3,
  type Quat,
  type Vec3,
} from "./rigidPose";
import type {
  BatchItem,
  PoseDocument,
  QuatWire,
  Sha256,
  ToothFrameDocument,
  ToothRef,
  ToothView,
  Vec3Wire,
} from "./types";

export const DOF_FIELDS = [
  "mesial_mm",
  "facial_mm",
  "extrusion_mm",
  "tip_deg",
  "torque_deg",
  "rotation_deg",
] as const;
export type DofField = (typeof DOF_FIELDS)[number];

/** Nudge steps are UI configuration (engineering), not clinical limits. */
export const NUDGE_STEPS = { mm: [0.05, 0.1, 0.25], deg: [0.5, 1, 2] } as const;

export interface ToothIncrement {
  rotation_wxyz: QuatWire;
  translation_mm: Vec3Wire;
}

export interface PoseValue {
  rotation_wxyz: QuatWire;
  translation_mm: Vec3Wire;
}

export interface FrameSigns {
  /** `m` of the tooth frame: +1 for Q1/Q3, −1 for Q2/Q4. */
  mesialSign: number;
  /** `ConventionConfig.rotation_sign` of the head plan. */
  rotationSign: number;
}

export const IDENTITY_INCREMENT: Readonly<ToothIncrement> = Object.freeze({
  rotation_wxyz: [1, 0, 0, 0] as QuatWire,
  translation_mm: [0, 0, 0] as Vec3Wire,
});

export function isLinearDof(dof: DofField): boolean {
  return dof.endsWith("_mm");
}

/** Rotation of `degrees` about frame axis 0 (x), 1 (y) or 2 (z), scalar-first. */
export function axisQuaternion(axis: 0 | 1 | 2, degrees: number): QuatWire {
  const half = (degrees * (Math.PI / 180)) / 2;
  const out: QuatWire = [Math.cos(half), 0, 0, 0];
  out[axis + 1] = Math.sin(half);
  return out;
}

/** The tooth-frame increment that moves one clinical DOF by `amount` (mm or degrees). */
export function dofIncrement(dof: DofField, amount: number, signs: FrameSigns): ToothIncrement {
  if (!Number.isFinite(amount)) throw new Error("increment_amount_invalid");
  const m = signs.mesialSign;
  const translation: Vec3Wire = [0, 0, 0];
  let rotation: QuatWire = [1, 0, 0, 0];
  switch (dof) {
    case "mesial_mm":
      translation[0] = m * amount;
      break;
    case "facial_mm":
      translation[1] = amount;
      break;
    case "extrusion_mm":
      translation[2] = amount;
      break;
    case "tip_deg":
      rotation = axisQuaternion(1, m * amount);
      break;
    case "torque_deg":
      rotation = axisQuaternion(0, -amount);
      break;
    case "rotation_deg":
      rotation = axisQuaternion(2, signs.rotationSign * m * amount);
      break;
  }
  return { rotation_wxyz: rotation, translation_mm: translation };
}

/** Stage-0 tooth frame `F`, row-major; its columns are the frame axes x, y, z in S. */
export function frameMatrix(frame: Pick<ToothFrameDocument, "axes">): Mat3 {
  const [x, y, z] = frame.axes;
  return [
    [x[0], y[0], z[0]],
    [x[1], y[1], z[1]],
    [x[2], y[2], z[2]],
  ];
}

/** The CURRENT tooth frame `R·F` of a pose, row-major. */
export function currentFrameMatrix(
  frame: Pick<ToothFrameDocument, "axes">,
  rotationWxyz: Quat,
): Mat3 {
  const r = quaternionToMatrix(rotationWxyz);
  const f = frameMatrix(frame);
  const row = (i: number): Vec3 => [
    r[i][0] * f[0][0] + r[i][1] * f[1][0] + r[i][2] * f[2][0],
    r[i][0] * f[0][1] + r[i][1] * f[1][1] + r[i][2] * f[2][1],
    r[i][0] * f[0][2] + r[i][1] * f[1][2] + r[i][2] * f[2][2],
  ];
  return [row(0), row(1), row(2)];
}

/**
 * Display-only preview of an increment on a pose, with the server's equations
 * (`frame_increment_to_world`, then `compose_increment`). The server result replaces it.
 */
export function previewPose(
  pose: Pick<PoseDocument, "rotation_wxyz" | "translation_mm">,
  frame: Pick<ToothFrameDocument, "axes">,
  increment: ToothIncrement,
): PoseValue {
  const current = currentFrameMatrix(frame, pose.rotation_wxyz);
  const [qWorld, tWorld] = frameIncrementToWorld(
    current,
    increment.rotation_wxyz,
    increment.translation_mm,
  );
  const [rotation, translation] = composeIncrement(
    pose.rotation_wxyz,
    pose.translation_mm,
    qWorld,
    tWorld,
  );
  return {
    rotation_wxyz: [rotation[0], rotation[1], rotation[2], rotation[3]],
    translation_mm: [translation[0], translation[1], translation[2]],
  };
}

export function isIdentityIncrement(increment: ToothIncrement): boolean {
  const [w, x, y, z] = increment.rotation_wxyz;
  return (
    Math.abs(w) === 1 &&
    x === 0 &&
    y === 0 &&
    z === 0 &&
    increment.translation_mm.every((value) => value === 0)
  );
}

/**
 * Why a pose edit of this tooth would be refused, with the server's error codes
 * (`domain/tooth_pose/history.py`, `treatment_v2._review_refusal`), or null if editable.
 * A REQUIRES_REVIEW frame keeps its tooth LOCKED and reports the review code first.
 */
export function poseEditRefusal(
  tooth: ToothView | null,
  frame: ToothFrameDocument | null | undefined,
): string | null {
  if (!tooth) return "tooth_not_in_version";
  if (tooth.role === "EXCLUDED") return "tooth_excluded";
  if (tooth.requires_review || frame?.status === "REQUIRES_REVIEW") {
    return "tooth_frame_requires_review";
  }
  if (tooth.role === "LOCKED") return "tooth_locked";
  if (!frame) return "tooth_frame_missing";
  if (!tooth.pose_editable) return "tooth_not_editable";
  return null;
}

export interface ToothRefusal {
  tooth_ref: ToothRef;
  code: string;
}

/**
 * Teeth of a multi-tooth pose edit that the server would refuse. A batch is one atomic
 * version: it moves every selected tooth or none, so no tooth is ever skipped silently.
 */
export function batchRefusals(
  refs: readonly ToothRef[],
  lookup: (ref: ToothRef) => {
    tooth: ToothView | null;
    frame: ToothFrameDocument | null | undefined;
  },
): ToothRefusal[] {
  const out: ToothRefusal[] = [];
  for (const ref of refs) {
    const { tooth, frame } = lookup(ref);
    const code = poseEditRefusal(tooth, frame);
    if (code) out.push({ tooth_ref: ref, code });
  }
  return out;
}

/**
 * One increment item per tooth, each built in that tooth's OWN current frame with its own
 * mesial sign: the same values give the same clinical motion in every quadrant.
 */
export function batchNudgeItems(
  refs: readonly ToothRef[],
  frames: Readonly<Record<ToothRef, Pick<ToothFrameDocument, "mesial_sign">>>,
  dof: DofField,
  amount: number,
  rotationSign: number,
): BatchItem[] {
  return refs.map((ref) => {
    const frame = frames[ref];
    if (!frame) throw new Error(`tooth_frame_missing:${ref}`);
    const increment = dofIncrement(dof, amount, { mesialSign: frame.mesial_sign, rotationSign });
    return {
      kind: "increment",
      tooth_ref: ref,
      frame: "CURRENT_TOOTH_FRAME",
      rotation_wxyz: increment.rotation_wxyz,
      translation_mm: increment.translation_mm,
      source: "nudge",
    };
  });
}

/**
 * One numeric item per tooth: that tooth's server-derived DOFs plus the same delta. The
 * server rebuilds each pose in the tooth's own frame; untouched DOFs stay exactly as derived.
 */
export function batchDeltaItems(
  teeth: readonly ToothView[],
  delta: Readonly<Partial<Record<DofField, number>>>,
  conventionConfigId: Sha256,
): BatchItem[] {
  return teeth.map((tooth) => {
    const dofs = tooth.dofs;
    if (!dofs) throw new Error(`dofs_unavailable:${tooth.tooth_ref}`);
    const values = {} as Record<DofField, number>;
    for (const field of DOF_FIELDS) values[field] = dofs[field] + (delta[field] ?? 0);
    return {
      kind: "numeric",
      tooth_ref: tooth.tooth_ref,
      dofs: values,
      convention_config_id: conventionConfigId,
    };
  });
}

/** `+0.25` / `-0.1` / `+2` (six significant digits, like Python's `{:+g}`). */
export function signedNumber(value: number): string {
  const text = String(Number(value.toPrecision(6)));
  return value >= 0 ? `+${text}` : text;
}

export function batchNudgeDescription(dof: DofField, amount: number, count: number): string {
  return `nudge ${dof} ${signedNumber(amount)} on ${count} teeth`;
}

export function batchDeltaDescription(
  delta: Readonly<Partial<Record<DofField, number>>>,
  count: number,
): string {
  const changes = DOF_FIELDS.filter((field) => (delta[field] ?? 0) !== 0)
    .map((field) => `${field} ${signedNumber(delta[field]!)}`)
    .join(", ");
  return `delta ${changes} on ${count} teeth`;
}

/** Plain-language explanation of a refusal code; the code itself is always shown too. */
export function refusalMessage(code: string): string {
  switch (code) {
    case "redo_unavailable":
      return "Nothing to redo: redo is only available right after an undo, before any other change.";
    case "undo_unavailable":
      return "Nothing to undo.";
    case "edit_no_change":
      return "That version already equals the current plan; nothing was changed.";
    case "batch_empty":
      return "Select at least one tooth.";
    case "dofs_unavailable":
      return "A selected tooth has no derived DOFs; typed entry is unavailable (nudges still apply).";
    case "staging_not_current":
      return "The staging changed on the server; the latest version is shown.";
    case "tooth_frame_requires_review":
      return "The tooth frame requires review; the tooth stays LOCKED and its movement is read-only.";
    case "tooth_locked":
      return "The tooth is LOCKED. Unlocking is a separate role change.";
    case "tooth_excluded":
      return "The tooth is EXCLUDED (missing in Verify Teeth) and is not planned.";
    case "tooth_frame_missing":
      return "No tooth frame is available for this tooth.";
    case "mutations_not_allowed":
      return "The plan is read-only (the accepted Verify Teeth source changed or the session is not current).";
    case "version_conflict":
      return "The plan changed on the server. The latest version is shown; apply your change again.";
    default:
      return "The movement could not be applied.";
  }
}
