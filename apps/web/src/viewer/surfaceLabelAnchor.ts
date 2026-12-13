/**
 * Tooth label anchor on the visible crown surface.
 *
 * The anchor is where a view ray through the tooth first meets that tooth, so the label sits on the
 * crown the doctor sees. With `screenBounds` (the crown's on-screen extent from its rendered
 * geometry) the ray goes through the centre of that extent, so the number is centred on the crown
 * both ways. When the centre is covered by a neighbour or the base, the label moves to the centre of
 * the crown's visible part. When no part of the tooth is visible, the label is hidden instead of
 * floating over the wrong anatomy.
 */

import * as THREE from "three";

/** On-screen extent in normalized device coordinates (-1…1). */
export interface ScreenBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface SurfaceLabelAnchorInput {
  raycaster: THREE.Raycaster;
  camera: THREE.Camera;
  /** Tooth centre in world space (rendered mesh); sets the depth of the aim point. */
  centroid: THREE.Vector3;
  tooth: THREE.Object3D;
  /** Visible tooth meshes that can hide the tooth (the tooth itself may be included). */
  occluders: readonly THREE.Object3D[];
  /**
   * Visible base surfaces (rebuilt scan). Teeth are drawn over the base with a depth bias, so the
   * base only hides a tooth when it is clearly in front of it.
   */
  bases?: readonly THREE.Object3D[];
  /** Tooth radius in scene units; enables the rays around the centroid (without `screenBounds`). */
  radius?: number;
  /** On-screen extent of the crown facing the camera (see `crownScreenBounds`). */
  screenBounds?: ScreenBounds | null;
  /** Distance (scene units, mm) another tooth must be in front of the crown point to hide it. */
  tolerance?: number;
  /** Distance (scene units, mm) the base must be in front of the crown point to hide it. */
  baseTolerance?: number;
}

const projected = new THREE.Vector3();
const sample = new THREE.Vector3();
const right = new THREE.Vector3();
const up = new THREE.Vector3();
const eye = new THREE.Vector3();
const direction = new THREE.Vector3();
const vertex = new THREE.Vector3();
const normal = new THREE.Vector3();
const view = new THREE.Vector3();
const inverseProjection = new THREE.Matrix4();
const normalMatrix = new THREE.Matrix3();

/**
 * View ray through a world point, built from the camera pose only. Unprojecting through
 * `projectionMatrixInverse` drifts when framing code updates the projection without its inverse.
 */
function aimAt(raycaster: THREE.Raycaster, camera: THREE.Camera, point: THREE.Vector3): void {
  if ((camera as THREE.OrthographicCamera).isOrthographicCamera) {
    direction.set(0, 0, -1).transformDirection(camera.matrixWorld);
    eye.copy(point).addScaledVector(direction, -1e4);
  } else {
    eye.setFromMatrixPosition(camera.matrixWorld);
    direction.copy(point).sub(eye).normalize();
  }
  raycaster.set(eye, direction);
  raycaster.camera = camera;
}

/** World point at normalized device coordinates (x, y, depth), from the current projection. */
function ndcToWorld(camera: THREE.Camera, x: number, y: number, depth: number, out: THREE.Vector3): THREE.Vector3 {
  inverseProjection.copy(camera.projectionMatrix).invert();
  return out.set(x, y, depth).applyMatrix4(inverseProjection).applyMatrix4(camera.matrixWorld);
}

const SAMPLE_OFFSETS: ReadonlyArray<readonly [number, number]> = [
  [0, 0],
  [0.35, 0],
  [-0.35, 0],
  [0, 0.35],
  [0, -0.35],
];
/** Rays per axis across the crown extent when its centre is covered. */
const VISIBLE_GRID = 5;
/** Vertices sampled per tooth for its on-screen extent. */
const MAX_BOUNDS_SAMPLES = 900;

function firstHit(raycaster: THREE.Raycaster, objects: readonly THREE.Object3D[], exclude: THREE.Object3D) {
  for (const hit of raycaster.intersectObjects(objects as THREE.Object3D[], false)) {
    if (hit.object !== exclude) return hit;
  }
  return undefined;
}

interface VisibilityTest {
  raycaster: THREE.Raycaster;
  camera: THREE.Camera;
  tooth: THREE.Object3D;
  occluders: readonly THREE.Object3D[];
  bases: readonly THREE.Object3D[];
  tolerance: number;
  baseTolerance: number;
}

/** Crown point seen through `point`, or null when the ray misses the tooth or something hides it. */
function visibleCrownPoint(test: VisibilityTest, point: THREE.Vector3): THREE.Vector3 | null {
  projected.copy(point).project(test.camera);
  if (projected.z <= -1 || projected.z >= 1) return null;
  aimAt(test.raycaster, test.camera, point);
  const own = test.raycaster.intersectObject(test.tooth, false)[0];
  if (!own) return null;
  const neighbour = firstHit(test.raycaster, test.occluders, test.tooth);
  if (neighbour && neighbour.distance < own.distance - test.tolerance) return null;
  const base = firstHit(test.raycaster, test.bases, test.tooth);
  if (base && base.distance < own.distance - test.baseTolerance) return null;
  return own.point.clone();
}

/**
 * On-screen extent of the part of a mesh facing the camera, from its rendered vertices (world
 * transform applied). Null when nothing of it is in front of the camera.
 */
export function crownScreenBounds(
  mesh: THREE.Mesh,
  camera: THREE.Camera,
  maxSamples = MAX_BOUNDS_SAMPLES,
): ScreenBounds | null {
  const geometry = mesh.geometry as THREE.BufferGeometry;
  const position = geometry.getAttribute("position");
  if (!position || position.count === 0) return null;
  const normals = geometry.getAttribute("normal");
  const orthographic = Boolean((camera as THREE.OrthographicCamera).isOrthographicCamera);
  if (orthographic) direction.set(0, 0, -1).transformDirection(camera.matrixWorld);
  else eye.setFromMatrixPosition(camera.matrixWorld);
  normalMatrix.getNormalMatrix(mesh.matrixWorld);
  const stride = Math.max(1, Math.ceil(position.count / maxSamples));
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < position.count; i += stride) {
    vertex.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld);
    if (normals) {
      normal.fromBufferAttribute(normals, i).applyMatrix3(normalMatrix);
      if (orthographic) view.copy(direction);
      else view.copy(vertex).sub(eye);
      if (normal.dot(view) >= 0) continue;
    }
    vertex.project(camera);
    if (vertex.z <= -1 || vertex.z >= 1) continue;
    minX = Math.min(minX, vertex.x);
    maxX = Math.max(maxX, vertex.x);
    minY = Math.min(minY, vertex.y);
    maxY = Math.max(maxY, vertex.y);
  }
  if (!Number.isFinite(minX)) return null;
  return { minX, minY, maxX, maxY };
}

/** World-space crown point for the label, or null when the tooth is not visible there. */
export function surfaceLabelAnchor({
  raycaster,
  camera,
  centroid,
  tooth,
  occluders,
  bases = [],
  radius = 0,
  screenBounds = null,
  tolerance = 0.2,
  baseTolerance = 1.5,
}: SurfaceLabelAnchorInput): THREE.Vector3 | null {
  const test: VisibilityTest = { raycaster, camera, tooth, occluders, bases, tolerance, baseTolerance };
  if (screenBounds) {
    projected.copy(centroid).project(camera);
    const depth = projected.z > -1 && projected.z < 1 ? projected.z : 0;
    const cx = (screenBounds.minX + screenBounds.maxX) / 2;
    const cy = (screenBounds.minY + screenBounds.maxY) / 2;
    const centre = visibleCrownPoint(test, ndcToWorld(camera, cx, cy, depth, sample));
    if (centre) return centre;
    // Centre covered: label the centre of the visible part of the crown.
    const hits: { x: number; y: number; point: THREE.Vector3 }[] = [];
    const width = screenBounds.maxX - screenBounds.minX;
    const height = screenBounds.maxY - screenBounds.minY;
    for (let iy = 0; iy < VISIBLE_GRID; iy += 1) {
      for (let ix = 0; ix < VISIBLE_GRID; ix += 1) {
        const x = screenBounds.minX + ((ix + 0.5) / VISIBLE_GRID) * width;
        const y = screenBounds.minY + ((iy + 0.5) / VISIBLE_GRID) * height;
        const point = visibleCrownPoint(test, ndcToWorld(camera, x, y, depth, sample));
        if (point) hits.push({ x, y, point });
      }
    }
    if (hits.length === 0) return null;
    const mx = hits.reduce((sum, hit) => sum + hit.x, 0) / hits.length;
    const my = hits.reduce((sum, hit) => sum + hit.y, 0) / hits.length;
    const middle = visibleCrownPoint(test, ndcToWorld(camera, mx, my, depth, sample));
    if (middle) return middle;
    let nearest = hits[0]!;
    for (const hit of hits) {
      if (Math.hypot(hit.x - mx, hit.y - my) < Math.hypot(nearest.x - mx, nearest.y - my)) nearest = hit;
    }
    return nearest.point;
  }
  right.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
  up.setFromMatrixColumn(camera.matrixWorld, 1).normalize();
  const offsets = radius > 0 ? SAMPLE_OFFSETS : SAMPLE_OFFSETS.slice(0, 1);
  for (const [dx, dy] of offsets) {
    const point = visibleCrownPoint(
      test,
      sample.copy(centroid).addScaledVector(right, dx * radius).addScaledVector(up, dy * radius),
    );
    if (point) return point;
  }
  return null;
}

/** Visible in the rendered scene (the object and every ancestor visible). */
export function visibleInScene(object: THREE.Object3D): boolean {
  for (let node: THREE.Object3D | null = object; node; node = node.parent) {
    if (!node.visible) return false;
  }
  return true;
}
