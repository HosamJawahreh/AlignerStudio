/**
 * FV-04.2 renderable instance surfaces.
 *
 * These triangles are derived from a validated prepared-mesh map.
 * Presentation spheres are not accepted as measurement or collision input.
 * The treatment gizmo is not attached to these objects.
 */

import * as THREE from "three";

import { applyFv04Highlight, instanceSeparationColor, type Fv04ViewerInstance } from "./fv04CadScene";

const DERIVED_CLASS = "DERIVED_GEOMETRY";
const DERIVED_TRUTH = "REQUIRES_REVIEW";

export interface Fv04DerivedHit {
  point: THREE.Vector3;
  faceIndex: number | undefined;
  geometryClass: string | undefined;
  positions: readonly (readonly [number, number, number])[];
  indices: readonly (readonly [number, number, number])[];
}

export interface Fv04DerivedAvailability {
  status: "NOT_AVAILABLE" | "COMPUTED_GEOMETRIC";
  reason: string | null;
  clinical: false;
  distance: number | null;
  intersects: boolean | null;
  faceIndices: number[] | null;
}

export function buildFv04DerivedGroup(instances: readonly Fv04ViewerInstance[]): {
  group: THREE.Group;
  meshes: THREE.Mesh[];
} {
  const group = new THREE.Group();
  group.name = "Fv04DerivedGeometry";
  const meshes: THREE.Mesh[] = [];
  for (const instance of instances) {
    const triangles = instance.derivedTriangles;
    if (!triangles || !triangleSetValid(triangles.positions, triangles.indices)) continue;
    const positions = new Float32Array(triangles.positions.length * 3);
    triangles.positions.forEach((point, index) => {
      positions[index * 3] = point[0];
      positions[index * 3 + 1] = point[1];
      positions[index * 3 + 2] = point[2];
    });
    const indices = triangles.indices.flat();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const baseColor = instanceSeparationColor(instance.instanceId);
    const mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshStandardMaterial({
        color: baseColor,
        roughness: 0.38,
        metalness: 0.02,
        side: THREE.DoubleSide,
      }),
    );
    const boundary = new THREE.LineSegments(
      new THREE.EdgesGeometry(geometry, 20),
      new THREE.LineBasicMaterial({ color: 0x2c3338, transparent: true, opacity: 0.28 }),
    );
    boundary.name = "presentation-boundary";
    boundary.userData = { presentationOnly: true, clinicalSurface: false };
    boundary.raycast = () => undefined;
    mesh.add(boundary);
    mesh.name = `fv04-derived-${instance.instanceId}`;
    mesh.visible = instance.visible;
    mesh.userData = {
      cadInstanceId: instance.instanceId,
      rawModelClass: instance.rawModelClass,
      modelConfidence: instance.modelConfidence,
      reviewState: instance.reviewState,
      fdi: null,
      truthState: DERIVED_TRUTH,
      geometryClass: DERIVED_CLASS,
      observedAnatomy: false,
      clinicalSurface: false,
      gizmoEligible: false,
      sourceSha256: triangles.sourceSha256,
      preparedSha256: triangles.preparedSha256,
      evidenceRunId: triangles.evidenceRunId,
      baseColor,
    };
    applyFv04Highlight(mesh, instance.selected && instance.visible);
    group.add(mesh);
    meshes.push(mesh);
  }
  return { group, meshes };
}

export function pickFv04DerivedInstance(
  raycaster: THREE.Raycaster,
  camera: THREE.Camera,
  pointer: THREE.Vector2,
  meshes: readonly THREE.Object3D[],
): {
  instanceId: string;
  point: THREE.Vector3;
  faceIndex: number;
  geometryClass: "DERIVED_GEOMETRY";
} | null {
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects([...meshes], false);
  const hit = hits.find((item) => {
    const data = item.object.userData as { geometryClass?: string; clinicalSurface?: boolean };
    return (
      item.object.visible &&
      data.geometryClass === DERIVED_CLASS &&
      data.clinicalSurface === false &&
      typeof item.faceIndex === "number"
    );
  });
  if (!hit || hit.faceIndex == null) return null;
  const instanceId = (hit.object.userData as { cadInstanceId?: string }).cadInstanceId;
  if (typeof instanceId !== "string") return null;
  return {
    instanceId,
    point: hit.point.clone(),
    faceIndex: hit.faceIndex,
    geometryClass: DERIVED_CLASS,
  };
}

export function fv04DerivedMeasurement(hits: readonly Fv04DerivedHit[]): Fv04DerivedAvailability {
  const refused = unavailable("not_derived_geometry");
  if (hits.length !== 2) return unavailable("deterministic_hit_absent");
  const faceIndices: number[] = [];
  for (const hit of hits) {
    if (hit.geometryClass !== DERIVED_CLASS || hit.faceIndex == null) return refused;
    const triangle = triangleAt(hit.positions, hit.indices[hit.faceIndex]);
    if (!triangle || barycentric(hit.point, triangle) == null) {
      return unavailable("hit_not_on_derived_surface");
    }
    faceIndices.push(hit.faceIndex);
  }
  return {
    status: "COMPUTED_GEOMETRIC",
    reason: null,
    clinical: false,
    distance: hits[0].point.distanceTo(hits[1].point),
    intersects: null,
    faceIndices,
  };
}

export function fv04DerivedCollision(
  surfaces: readonly {
    geometryClass: string;
    positions: readonly (readonly [number, number, number])[];
    indices: readonly (readonly [number, number, number])[];
  }[],
): Fv04DerivedAvailability {
  const valid = surfaces.filter(
    (surface) =>
      surface.geometryClass === DERIVED_CLASS &&
      triangleSetValid(surface.positions, surface.indices),
  );
  if (valid.length < 2) return unavailable("fewer_than_two_derived_surfaces");
  let intersects = false;
  for (let left = 0; left < valid.length; left += 1) {
    for (let right = left + 1; right < valid.length; right += 1) {
      if (surfacesIntersect(valid[left], valid[right])) {
        intersects = true;
        break;
      }
    }
    if (intersects) break;
  }
  return {
    status: "COMPUTED_GEOMETRIC",
    reason: null,
    clinical: false,
    distance: null,
    intersects,
    faceIndices: null,
  };
}

function unavailable(reason: string): Fv04DerivedAvailability {
  return {
    status: "NOT_AVAILABLE",
    reason,
    clinical: false,
    distance: null,
    intersects: null,
    faceIndices: null,
  };
}

function triangleSetValid(
  positions: readonly (readonly [number, number, number])[],
  indices: readonly (readonly [number, number, number])[],
): boolean {
  if (positions.length < 3 || indices.length < 1) return false;
  return indices.every(
    ([a, b, c]) =>
      a >= 0 &&
      b >= 0 &&
      c >= 0 &&
      a < positions.length &&
      b < positions.length &&
      c < positions.length,
  );
}

function triangleAt(
  positions: readonly (readonly [number, number, number])[],
  triangle: readonly [number, number, number] | undefined,
): [THREE.Vector3, THREE.Vector3, THREE.Vector3] | null {
  if (!triangle) return null;
  if (triangle.some((index) => index < 0 || index >= positions.length)) return null;
  return triangle.map((index) => new THREE.Vector3(...positions[index])) as [
    THREE.Vector3,
    THREE.Vector3,
    THREE.Vector3,
  ];
}

function barycentric(
  point: THREE.Vector3,
  triangle: [THREE.Vector3, THREE.Vector3, THREE.Vector3],
): [number, number, number] | null {
  const [a, b, c] = triangle;
  const edgeU = b.clone().sub(a);
  const edgeV = c.clone().sub(a);
  const offset = point.clone().sub(a);
  const dot00 = edgeU.dot(edgeU);
  const dot01 = edgeU.dot(edgeV);
  const dot02 = edgeU.dot(offset);
  const dot11 = edgeV.dot(edgeV);
  const dot12 = edgeV.dot(offset);
  const denominator = dot00 * dot11 - dot01 * dot01;
  if (Math.abs(denominator) < 1e-15) return null;
  const u = (dot11 * dot02 - dot01 * dot12) / denominator;
  const v = (dot00 * dot12 - dot01 * dot02) / denominator;
  const w = 1 - u - v;
  if (u < -1e-6 || v < -1e-6 || w < -1e-6) return null;
  const reconstructed = a
    .clone()
    .multiplyScalar(w)
    .add(b.clone().multiplyScalar(u))
    .add(c.clone().multiplyScalar(v));
  if (reconstructed.distanceTo(point) > 1e-5) return null;
  return [w, u, v];
}

function surfacesIntersect(
  left: {
    positions: readonly (readonly [number, number, number])[];
    indices: readonly (readonly [number, number, number])[];
  },
  right: {
    positions: readonly (readonly [number, number, number])[];
    indices: readonly (readonly [number, number, number])[];
  },
): boolean {
  for (const first of left.indices) {
    const firstTriangle = triangleAt(left.positions, first);
    if (!firstTriangle) return false;
    for (const second of right.indices) {
      const secondTriangle = triangleAt(right.positions, second);
      if (!secondTriangle) return false;
      if (trianglePairIntersects(firstTriangle, secondTriangle)) return true;
    }
  }
  return false;
}

function trianglePairIntersects(
  first: [THREE.Vector3, THREE.Vector3, THREE.Vector3],
  second: [THREE.Vector3, THREE.Vector3, THREE.Vector3],
): boolean {
  const edges: [number, number][] = [
    [0, 1],
    [1, 2],
    [2, 0],
  ];
  return edges.some(
    ([start, end]) =>
      segmentHitsTriangle(first[start], first[end], second) ||
      segmentHitsTriangle(second[start], second[end], first),
  );
}

function segmentHitsTriangle(
  origin: THREE.Vector3,
  end: THREE.Vector3,
  triangle: [THREE.Vector3, THREE.Vector3, THREE.Vector3],
): boolean {
  const direction = end.clone().sub(origin);
  const edge1 = triangle[1].clone().sub(triangle[0]);
  const edge2 = triangle[2].clone().sub(triangle[0]);
  const pvec = direction.clone().cross(edge2);
  const determinant = edge1.dot(pvec);
  if (Math.abs(determinant) < 1e-12) return false;
  const inverse = 1 / determinant;
  const tvec = origin.clone().sub(triangle[0]);
  const u = tvec.dot(pvec) * inverse;
  if (u < -1e-8 || u > 1 + 1e-8) return false;
  const qvec = tvec.clone().cross(edge1);
  const v = direction.dot(qvec) * inverse;
  if (v < -1e-8 || u + v > 1 + 1e-8) return false;
  const t = edge2.dot(qvec) * inverse;
  return t >= -1e-8 && t <= 1 + 1e-8;
}
