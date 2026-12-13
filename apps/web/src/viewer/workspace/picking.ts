/**
 * BVH-capable picking foundation.
 *
 * Uses Three.js Raycaster today. Optionally enables three-mesh-bvh accelerated
 * raycasting for large meshes. Selection always returns existing mesh userData
 * keys — never invents FDI.
 */

import * as THREE from "three";
import {
  acceleratedRaycast,
  computeBoundsTree,
  disposeBoundsTree,
} from "three-mesh-bvh";

export interface PickingHit {
  object: THREE.Object3D;
  point: THREE.Vector3;
  distance: number;
  /** Semantic key from mesh userData.toothKey / toothRef — may be null. */
  toothKey: string | null;
  faceIndex?: number | null;
}

export interface PickerOptions {
  /** When true, use BVH-accelerated raycast on prepared meshes. */
  preferBvh?: boolean;
}

let bvhAccelerated = false;

type BoundsTreeGeometry = THREE.BufferGeometry & {
  computeBoundsTree?: typeof computeBoundsTree;
  disposeBoundsTree?: typeof disposeBoundsTree;
  boundsTree?: unknown;
};

/** Enable three-mesh-bvh acceleration for Mesh raycasting. */
export function enableBvhAcceleration(): boolean {
  THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
  THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
  THREE.Mesh.prototype.raycast = acceleratedRaycast;
  bvhAccelerated = true;
  return true;
}

/** Attempt enable — always succeeds when the package is installed (FV-01 ADOPT). */
export async function tryEnableBvhAcceleration(): Promise<boolean> {
  return enableBvhAcceleration();
}

export function isBvhAccelerationEnabled(): boolean {
  return bvhAccelerated;
}

/** False when the object or any ancestor is hidden; Raycaster still intersects hidden meshes. */
export function isRenderedVisible(object: THREE.Object3D): boolean {
  for (let node: THREE.Object3D | null = object; node; node = node.parent) {
    if (!node.visible) return false;
  }
  return true;
}

export function pickToothFromPointer(
  raycaster: THREE.Raycaster,
  camera: THREE.Camera,
  pointer: THREE.Vector2,
  candidates: readonly THREE.Object3D[],
  options: PickerOptions = {},
): PickingHit | null {
  void options.preferBvh;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects([...candidates], false);
  const hit = hits.find((item) => {
    const data = item.object.userData as {
      presentationOnly?: boolean;
      toothKey?: string;
      role?: string;
      geometryClass?: string;
    };
    // Cervical overlays are presentation-only and must not steal tooth picks.
    if (data.presentationOnly && data.role !== "labeled-source-surface") return false;
    return true;
  });
  if (!hit) return null;
  const data = hit.object.userData as {
    toothKey?: string;
    toothRef?: string;
    role?: string;
    geometryClass?: string;
    vertexLabels?: number[];
    arch?: "upper" | "lower";
  };
  let toothKey = data.toothKey ?? data.toothRef ?? null;
  // ORIGINAL_SOURCE_LABELED: resolve instance from face majority labels.
  if (
    !toothKey &&
    (data.role === "labeled-source-surface" || data.geometryClass === "ORIGINAL_SOURCE_LABELED") &&
    Array.isArray(data.vertexLabels) &&
    hit.faceIndex != null
  ) {
    const mesh = hit.object as THREE.Mesh;
    const index = mesh.geometry.getIndex();
    if (index) {
      const i0 = index.getX(hit.faceIndex * 3);
      const i1 = index.getX(hit.faceIndex * 3 + 1);
      const i2 = index.getX(hit.faceIndex * 3 + 2);
      const votes = [data.vertexLabels[i0], data.vertexLabels[i1], data.vertexLabels[i2]].filter(
        (v): v is number => typeof v === "number" && v >= 0,
      );
      if (votes.length > 0) {
        const counts = new Map<number, number>();
        for (const v of votes) counts.set(v, (counts.get(v) ?? 0) + 1);
        let best = votes[0]!;
        let bestCount = 0;
        for (const [id, count] of counts) {
          if (count > bestCount) {
            best = id;
            bestCount = count;
          }
        }
        const arch = data.arch ?? "upper";
        toothKey = `${arch}:instance:${best}`;
      }
    }
  }
  return {
    object: hit.object,
    point: hit.point.clone(),
    distance: hit.distance,
    toothKey,
    faceIndex: hit.faceIndex ?? null,
  };
}

/** Prepare a mesh for optional BVH after geometry is built. */
export function prepareMeshForPicking(mesh: THREE.Mesh): void {
  if (!bvhAccelerated) return;
  const geometry = mesh.geometry as BoundsTreeGeometry;
  if (geometry && typeof geometry.computeBoundsTree === "function") {
    geometry.computeBoundsTree();
  }
}

/** Dispose BVH tree on a mesh geometry when present. */
export function disposeMeshBoundsTree(mesh: THREE.Mesh): void {
  const geometry = mesh.geometry as BoundsTreeGeometry;
  if (geometry?.boundsTree && typeof geometry.disposeBoundsTree === "function") {
    geometry.disposeBoundsTree();
  }
}
