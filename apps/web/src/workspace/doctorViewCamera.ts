/**
 * Doctor ViewPad → canonical camera preset binding (Screen 2).
 * Single source for the live viewport, unit tests, and the real-case capture
 * harness. Camera / presentation only — never alters clinical geometry.
 */

import * as THREE from "three";
import {
  cameraPresetDirection,
  type CameraPresetId,
} from "../viewer/workspace/cameraNavigation";
import { stableViewDirection } from "../viewer/workspace/fitTargets";
import type { ArchIsolationMode } from "../components/WorkspaceViewportChrome";
import type { DoctorViewId } from "./DoctorViewPad";

export interface DoctorViewCamera {
  id: DoctorViewId;
  label: string;
  testId: string;
  preset: CameraPresetId;
  archMode: ArchIsolationMode;
  /** `data-frame-reason` StageViewer writes once this preset is applied. */
  frameReason: string;
}

export const DOCTOR_VIEW_CAMERAS: readonly DoctorViewCamera[] = [
  {
    id: "front",
    label: "Front",
    testId: "doctor-view-front",
    preset: "front",
    archMode: "both",
    frameReason: "explicit-preset-front",
  },
  {
    id: "three_quarter",
    label: "3-quarter",
    testId: "doctor-view-three-quarter",
    preset: "three_quarter",
    archMode: "both",
    frameReason: "explicit-preset-three_quarter",
  },
  {
    id: "upper",
    label: "Upper",
    testId: "doctor-view-upper",
    preset: "upper",
    archMode: "upper",
    frameReason: "explicit-fit-arch-upper",
  },
  {
    id: "lower",
    label: "Lower",
    testId: "doctor-view-lower",
    preset: "lower",
    archMode: "lower",
    frameReason: "explicit-fit-arch-lower",
  },
];

export function doctorViewCamera(view: DoctorViewId): DoctorViewCamera {
  const match = DOCTOR_VIEW_CAMERAS.find((item) => item.id === view);
  if (!match) throw new Error(`Unknown doctor view: ${view}`);
  return match;
}

/**
 * View-cube faces as view directions (Edit Scans). A face is labelled with the view you get when
 * you click it, so the −Y face is "Upper" (look up at the upper occlusal surface) and the +Y face
 * is "Lower". Sides follow the patient: +X is the patient's left.
 */
export const DOCTOR_VIEW_CUBE_LABELS = {
  top: "Lower",
  bottom: "Upper",
  front: "Front",
  back: "Back",
  left: "Right",
  right: "Left",
} as const;

/**
 * Canonical Doctor view for a clicked view-cube element (the element's direction in cube space).
 * Front, Upper, Lower and the front-right corner/edge (3-quarter) use the validated presets;
 * every other element returns null and keeps the cube's own free rotation.
 */
export function viewCubeTargetForDirection(direction: readonly [number, number, number]): DoctorViewId | null {
  const [x, y, z] = direction;
  const length = Math.hypot(x, y, z);
  if (!(length > 1e-9)) return null;
  const nx = x / length;
  const ny = y / length;
  const nz = z / length;
  if (ny < -0.9) return "upper";
  if (ny > 0.9) return "lower";
  if (nz > 0.9) return "front";
  if (nx > 0.3 && nz > 0.3 && ny > -0.3) return "three_quarter";
  return null;
}

/**
 * Camera to apply when the doctor changes the Upper / Both / Lower selector so the view stays
 * meaningful: an occlusal view of the hidden arch would only show the other model's base.
 * Front and 3-quarter compositions are kept as they are (null = do not move the camera).
 */
export function archSelectionCamera(
  currentView: DoctorViewId | null,
  selection: "upper" | "both" | "lower",
): DoctorViewId | null {
  if (selection === "upper") return currentView === "lower" ? "upper" : null;
  if (selection === "lower") return currentView === "upper" ? "lower" : null;
  return currentView === "upper" || currentView === "lower" ? "front" : null;
}

/** Applied camera direction (target → camera) for a doctor view, after framing stabilisation. */
export function expectedDoctorViewDirection(view: DoctorViewId): [number, number, number] {
  const dir = stableViewDirection(
    new THREE.Vector3(...cameraPresetDirection(doctorViewCamera(view).preset)),
  );
  return [dir.x, dir.y, dir.z];
}

export function parseVec3Attribute(value: string | null | undefined): [number, number, number] | null {
  if (!value) return null;
  const parts = value.split(",").map((part) => Number(part.trim()));
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) return null;
  return [parts[0]!, parts[1]!, parts[2]!];
}

export interface CameraPoseAttributes {
  cameraPos: string | null | undefined;
  cameraTarget: string | null | undefined;
  frameReason: string | null | undefined;
}

export interface DoctorViewPoseCheck {
  view: DoctorViewId;
  preset: CameraPresetId;
  ok: boolean;
  canonicalPreset: boolean;
  orientationCorrect: boolean;
  direction: [number, number, number] | null;
  expected: [number, number, number];
  alignment: number | null;
  reasons: string[];
}

/** Minimum cosine between applied and canonical direction (2-decimal DOM rounding tolerated). */
export const POSE_ALIGNMENT_MIN = 0.995;

/**
 * Verifies a captured viewport pose against the canonical Doctor preset.
 * Upper must look at the upper arch from below (−Y), Lower from above (+Y);
 * every Doctor view sits on the anterior (+Z) side of the model.
 */
export function checkDoctorViewPose(
  view: DoctorViewId,
  attributes: CameraPoseAttributes,
): DoctorViewPoseCheck {
  const camera = doctorViewCamera(view);
  const expected = expectedDoctorViewDirection(view);
  const reasons: string[] = [];

  const frameReasonOk = attributes.frameReason === camera.frameReason;
  if (!frameReasonOk) {
    reasons.push(
      `frame reason is "${attributes.frameReason ?? "missing"}", expected "${camera.frameReason}"`,
    );
  }

  const pos = parseVec3Attribute(attributes.cameraPos);
  const target = parseVec3Attribute(attributes.cameraTarget);
  let direction: [number, number, number] | null = null;
  let alignment: number | null = null;
  if (!pos || !target) {
    reasons.push("camera pose attributes are missing or malformed");
  } else {
    const d = new THREE.Vector3(pos[0] - target[0], pos[1] - target[1], pos[2] - target[2]);
    if (d.lengthSq() < 1e-8) {
      reasons.push("camera position equals target");
    } else {
      d.normalize();
      direction = [d.x, d.y, d.z];
      alignment = d.dot(new THREE.Vector3(...expected));
      if (alignment < POSE_ALIGNMENT_MIN) {
        reasons.push(`camera direction deviates from canonical ${camera.preset} preset (cos=${alignment.toFixed(4)})`);
      }
    }
  }

  let orientationCorrect = false;
  if (direction) {
    const [, y, z] = direction;
    if (view === "upper") orientationCorrect = y < -0.5 && z > 0;
    else if (view === "lower") orientationCorrect = y > 0.5 && z > 0;
    else orientationCorrect = z > 0.5 && Math.abs(y) < 0.3;
    if (!orientationCorrect) reasons.push(`${view} orientation sign is wrong`);
  }

  const canonicalPreset = frameReasonOk && alignment !== null && alignment >= POSE_ALIGNMENT_MIN;
  return {
    view,
    preset: camera.preset,
    ok: canonicalPreset && orientationCorrect,
    canonicalPreset,
    orientationCorrect,
    direction,
    expected,
    alignment,
    reasons,
  };
}
