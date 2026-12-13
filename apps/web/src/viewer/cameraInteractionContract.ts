/**
 * Camera / UI interaction contract for Screen 2.
 * Tool activation must never mutate camera pose.
 */

export interface CameraPoseSnapshot {
  position: readonly [number, number, number];
  target: readonly [number, number, number];
  near: number;
  far: number;
}

export function cameraPoseEqual(
  a: CameraPoseSnapshot,
  b: CameraPoseSnapshot,
  epsilon = 1e-6,
): boolean {
  const near = (x: number, y: number) => Math.abs(x - y) <= epsilon;
  return (
    near(a.position[0], b.position[0]) &&
    near(a.position[1], b.position[1]) &&
    near(a.position[2], b.position[2]) &&
    near(a.target[0], b.target[0]) &&
    near(a.target[1], b.target[1]) &&
    near(a.target[2], b.target[2]) &&
    near(a.near, b.near) &&
    near(a.far, b.far)
  );
}

/** Tools that may mutate prepared geometry — none may call fit-case. */
export const EDIT_SCANS_GEOMETRY_TOOLS = [
  "orient",
  "trim",
  "extrude",
  "pinch",
  "sculpt",
  "smooth",
  "clean",
] as const;

export const EDIT_SCANS_CAMERA_TOOLS = ["fit"] as const;

export function toolMayMutateCamera(toolId: string): boolean {
  return (EDIT_SCANS_CAMERA_TOOLS as readonly string[]).includes(toolId);
}

export function toolMayMutateGeometry(toolId: string): boolean {
  return (EDIT_SCANS_GEOMETRY_TOOLS as readonly string[]).includes(toolId);
}
