/**
 * Deterministic camera fit targets for case / arch / selected tooth (WP-03).
 * R9: professional CAD fill — model must dominate the viewport.
 */

import * as THREE from "three";
import type { FitRequest } from "./cameraNavigation";
import { describeFitRequest } from "./cameraNavigation";

export interface FitBoundsResult {
  bounds: THREE.Box3;
  sphere: THREE.Sphere;
  label: string;
}

export function computeObjectBounds(objects: readonly THREE.Object3D[]): THREE.Box3 {
  const bounds = new THREE.Box3();
  for (const object of objects) {
    if (!object.visible) continue;
    bounds.expandByObject(object);
  }
  return bounds;
}

/**
 * Resolve fit bounds from mesh records keyed by toothKey / arch.
 * Selection identity is semantic key — never array index.
 */
export function resolveFitBounds(input: {
  request: FitRequest;
  meshes: ReadonlyArray<{
    object: THREE.Object3D;
    toothKey: string;
    arch: "upper" | "lower";
  }>;
  fallbackGroup: THREE.Object3D;
}): FitBoundsResult | null {
  const { request, meshes, fallbackGroup } = input;
  let targets: THREE.Object3D[] = [];

  if (request.target === "selected") {
    const keys = new Set(
      request.selectedKeys && request.selectedKeys.length > 0
        ? request.selectedKeys
        : request.selectedKey
          ? [request.selectedKey]
          : [],
    );
    targets = meshes.filter((item) => keys.has(item.toothKey)).map((item) => item.object);
  } else if (request.target === "arch") {
    const arch = request.arch;
    if (!arch) return null;
    targets = meshes.filter((item) => item.arch === arch).map((item) => item.object);
  } else {
    const visible = meshes.filter((item) => item.object.visible).map((item) => item.object);
    const bounds = visible.length > 0 ? computeObjectBounds(visible) : new THREE.Box3().setFromObject(fallbackGroup);
    if (bounds.isEmpty()) return null;
    return {
      bounds,
      sphere: bounds.getBoundingSphere(new THREE.Sphere()),
      label: describeFitRequest(request),
    };
  }

  if (targets.length === 0) return null;
  const bounds = computeObjectBounds(targets);
  if (bounds.isEmpty()) return null;
  return {
    bounds,
    sphere: bounds.getBoundingSphere(new THREE.Sphere()),
    label: describeFitRequest(request),
  };
}

/**
 * Distance / radius so a bounding sphere fills `fill` of the vertical FOV.
 * Higher fill frames the subject larger. Values stay below 1 so the silhouette
 * keeps a margin and does not clip the viewport edge.
 */
export function framingDistanceFactor(fovDegrees: number, fill: number): number {
  const clamped = Math.min(0.92, Math.max(0.35, fill));
  const half = THREE.MathUtils.degToRad((fovDegrees * clamped) / 2);
  const tangent = Math.tan(half);
  if (tangent < 1e-4) return 3.2;
  return 1 / tangent;
}

/**
 * Aspect-aware distance for an AABB along a view direction.
 * Fits the projected width and height so elongated dental arches fill the
 * viewport without the empty space a bounding-sphere fit leaves.
 */
export function framingDistanceForBounds(input: {
  bounds: THREE.Box3;
  direction: THREE.Vector3;
  fovDegrees: number;
  aspect: number;
  fill: number;
}): number {
  const size = new THREE.Vector3();
  input.bounds.getSize(size);
  const hx = Math.max(size.x * 0.5, 1e-4);
  const hy = Math.max(size.y * 0.5, 1e-4);
  const hz = Math.max(size.z * 0.5, 1e-4);

  const dir = stableViewDirection(input.direction);
  const worldUp = new THREE.Vector3(0, 1, 0);
  if (Math.abs(dir.dot(worldUp)) > 0.95) worldUp.set(0, 0, 1);
  const right = new THREE.Vector3().crossVectors(worldUp, dir).normalize();
  const camUp = new THREE.Vector3().crossVectors(dir, right).normalize();

  const halfWidth = hx * Math.abs(right.x) + hy * Math.abs(right.y) + hz * Math.abs(right.z);
  const halfHeight = hx * Math.abs(camUp.x) + hy * Math.abs(camUp.y) + hz * Math.abs(camUp.z);

  const fill = Math.min(0.92, Math.max(MIN_FRAMING_FILL, input.fill));
  const vHalf = THREE.MathUtils.degToRad(input.fovDegrees / 2);
  const hHalf = Math.atan(Math.tan(vHalf) * Math.max(input.aspect, 1e-4));
  const distV = halfHeight / Math.max(Math.tan(vHalf) * fill, 1e-6);
  const distH = halfWidth / Math.max(Math.tan(hHalf) * fill, 1e-6);
  // Tight margin — model stays dominant; overlays must not force a tiny subject.
  return Math.max(distV, distH, 1e-3) * 1.02;
}

/** Camera position for bounds look-at — aspect-aware framing. */
export function cameraPositionForBounds(
  bounds: THREE.Box3,
  direction: THREE.Vector3,
  fovDegrees: number,
  aspect: number,
  fill: number,
): { position: THREE.Vector3; target: THREE.Vector3; sphere: THREE.Sphere } {
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  const distance = framingDistanceForBounds({
    bounds,
    direction,
    fovDegrees,
    aspect,
    fill,
  });
  const dir = stableViewDirection(direction);
  return {
    position: sphere.center.clone().addScaledVector(dir, distance),
    target: sphere.center.clone(),
    sphere,
  };
}

/**
 * Dental framing fills — fraction of usable FOV occupied by the model.
 * R9 recovery: Edit Scans / Verify must read as professional CAD, not a tiny clay.
 */
export const PRESENTATION_FIT_FILL = {
  case: 0.82,
  /** Verify Teeth — model should dominate Front / 3-quarter doctor views. */
  verify: 0.88,
  arch: 0.86,
  /** Verify occlusal arch isolation — slightly tighter than generic arch. */
  verifyArch: 0.9,
  selection: 0.88,
  /** Screen 3 treatment plan: the arch should dominate the usable CAD viewport. */
  treatmentPlan: 0.74,
  /** Imported upper+lower scans — large enough to edit. */
  scan: 0.8,
} as const;

/**
 * Edit Scans scan viewport (shared by Segmentation): linear scale applied on top of the scan fill.
 * 0.62 linear brings the scan fill close to Screen 3's compact treatment-plan framing.
 * Camera distance only — vertices, hashes and measurements are never scaled.
 */
export const SCAN_PRESENTATION_SCALE = 0.62;

/** Linear model-size reduction applied to every viewer's fitted camera framing. */
export const MODEL_PRESENTATION_SCALE = 0.75;

/** Lowest fill the bounds framing accepts. */
export const MIN_FRAMING_FILL = 0.2;

/** Bump when framing math changes so remounts invalidate preserved camera poses. */
export const PRESENTATION_FIT_REVISION = 12;

/** Overlay-safe framing metrics for a viewport that has floating chrome. */
export function framingViewportMetrics(input: {
  width: number;
  height: number;
  /** When true, reserve space for Edit Scans overlays (tool rail + bottom transport). */
  scanPrimary?: boolean;
  fill?: number;
}): { aspect: number; fill: number } {
  const width = Math.max(1, input.width);
  const height = Math.max(1, input.height);
  const insetL = input.scanPrimary ? 120 : 20;
  const insetR = 24;
  const insetT = 16;
  const insetB = input.scanPrimary ? 56 : 24;
  const usableW = Math.max(64, width - insetL - insetR);
  const usableH = Math.max(64, height - insetT - insetB);
  const baseFill = input.fill ?? (input.scanPrimary ? PRESENTATION_FIT_FILL.scan : PRESENTATION_FIT_FILL.case);
  const areaRatio = (usableW * usableH) / (width * height);
  const minimumFill = input.fill !== undefined ? 0.48 : 0.62;
  const fill = Math.min(
    0.92,
    Math.max(minimumFill, baseFill * Math.min(1, Math.sqrt(Math.max(areaRatio, 0.45)) + 0.02)),
  );
  return {
    aspect: usableW / usableH,
    fill: (input.scanPrimary ? fill * SCAN_PRESENTATION_SCALE : fill) * MODEL_PRESENTATION_SCALE,
  };
}

/**
 * Keep a view direction off the world-up axis.
 * A camera placed exactly on +Y with the default up vector rolls and hides the occlusal plane.
 */
export function stableViewDirection(direction: THREE.Vector3): THREE.Vector3 {
  const dir = direction.clone();
  if (dir.lengthSq() < 1e-8) dir.set(0, 0.55, 1);
  dir.normalize();
  if (Math.abs(dir.y) > 0.96) {
    // Keep the preset's own anterior/posterior side; occlusal presets tilt toward +Z.
    dir.z += dir.z >= 0 ? 0.28 : -0.28;
    dir.normalize();
  }
  return dir;
}

/** Camera position for a sphere look-at — shared framing math. */
export function cameraPositionForSphere(
  sphere: THREE.Sphere,
  direction: THREE.Vector3,
  distanceFactor = 2.5,
): THREE.Vector3 {
  const dir = stableViewDirection(direction);
  return sphere.center.clone().addScaledVector(dir, Math.max(sphere.radius, 1) * distanceFactor);
}

export function nearFarForSphere(sphere: THREE.Sphere): { near: number; far: number } {
  const radius = Math.max(sphere.radius, 1);
  return {
    near: Math.max(0.01, radius / 100),
    far: Math.max(100, radius * 20),
  };
}
