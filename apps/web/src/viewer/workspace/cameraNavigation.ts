/**
 * Camera navigation / orientation-cube / fit architecture.
 * Foundation only — StageViewer may adopt these helpers incrementally.
 */

export type CameraPresetId =
  | "full_case"
  | "occlusal"
  | "front"
  | "three_quarter"
  | "back"
  | "left"
  | "right"
  | "upper"
  | "lower"
  | "selected";

export type FitTarget = "selected" | "arch" | "case";

export interface CameraPreset {
  id: CameraPresetId;
  label: string;
  /** Unit direction looking toward the origin. */
  direction: readonly [number, number, number];
}

/**
 * Deterministic dental presets — axis-pure after display-frame alignment.
 * FRONT is the default clinical review view.
 * three_quarter uses an explicit camera direction (no baked display-frame yaw).
 */
export const CAMERA_PRESETS: readonly CameraPreset[] = [
  { id: "full_case", label: "Front", direction: [0, 0, 1] },
  { id: "front", label: "Front", direction: [0, 0, 1] },
  /** ~35° azimuth from +Z in presentation space — not a second yaw stack. */
  { id: "three_quarter", label: "3-quarter", direction: [0.58, 0.1, 0.81] },
  { id: "right", label: "Right", direction: [1, 0.08, 0] },
  { id: "left", label: "Left", direction: [-1, 0.08, 0] },
  /** Y-up source frame: upper crowns point −Y (view from below), lower crowns point +Y. */
  { id: "upper", label: "Upper Occlusal", direction: [0, -1, 0.22] },
  { id: "lower", label: "Lower Occlusal", direction: [0, 1, 0.22] },
  { id: "selected", label: "Selected", direction: [0, 0.06, 1] },
  { id: "occlusal", label: "Upper Occlusal", direction: [0, -1, 0.22] },
  { id: "back", label: "Back", direction: [0, 0.05, -1] },
] as const;

/** Compact doctor-facing presets for Screen 2 view pad. */
export const DOCTOR_CAMERA_PRESETS: readonly CameraPresetId[] = [
  "front",
  "three_quarter",
  "upper",
  "lower",
] as const;

export interface OrientationCubeFace {
  id: CameraPresetId;
  label: string;
}

/** Orientation-cube face map — UI chrome only; does not alter clinical coordinates. */
export const ORIENTATION_CUBE_FACES: readonly OrientationCubeFace[] = [
  { id: "front", label: "F" },
  { id: "back", label: "B" },
  { id: "left", label: "L" },
  { id: "right", label: "R" },
  { id: "upper", label: "U" },
  { id: "lower", label: "Lo" },
];

export interface FitRequest {
  target: FitTarget;
  arch?: "upper" | "lower";
  selectedKey?: string | null;
  /** Semantic keys. Fit selection uses these instead of a mesh index. */
  selectedKeys?: readonly string[];
}

export function describeFitRequest(request: FitRequest): string {
  if (request.target === "selected") return "Fit selected tooth";
  if (request.target === "arch") return `Fit ${request.arch ?? "arch"}`;
  return "Fit case";
}

/** Expected doctor-facing view class for preset audit (after display-frame alignment). */
export type CameraViewClass = "anterior" | "three_quarter" | "occlusal_upper" | "occlusal_lower";

export function classifyCameraPresetView(preset: CameraPresetId): CameraViewClass | null {
  switch (preset) {
    case "front":
    case "full_case":
      return "anterior";
    case "three_quarter":
      return "three_quarter";
    case "upper":
    case "occlusal":
      return "occlusal_upper";
    case "lower":
      return "occlusal_lower";
    default:
      return null;
  }
}

/** Unit view direction for preset — matches StageViewer PRESET_DIRECTIONS. */
export function cameraPresetDirection(preset: CameraPresetId): readonly [number, number, number] {
  const match = CAMERA_PRESETS.find((item) => item.id === preset);
  return match?.direction ?? [0, 0.05, 1];
}
