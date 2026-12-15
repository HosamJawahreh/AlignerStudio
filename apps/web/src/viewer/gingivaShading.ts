/**
 * Verify gingiva presentation shading normals (render-time attribute, PRESENTATION ONLY).
 *
 * The accepted base is one welded mesh whose scan facets (~0.19 mm) sit next to coarse generated
 * skirt facets (~2.8 mm). Drawn with flat per-facet STL normals the two read as separate layers.
 * This module derives crease-aware smoothed per-corner shading normals for the WHOLE base.
 *
 * Contract (enforced by tests):
 * - input positions are never read back into, or written to, any mesh: the result is a new normal
 *   array of the same length (one unit normal per triangle corner);
 * - topology is never changed (no vertices/faces created, removed or reordered);
 * - deterministic: same positions -> bit-identical normals;
 * - faces across a real crease keep their own facet normal (no blind smoothing);
 * - any invalid input returns null, and the caller keeps the existing facet normals.
 *
 * Validated against the offline bake-off (`scripts/screen2_gingiva_bakeoff.py`,
 * `smooth_corner_normals`: crease 40 deg, 6 crease-gated relax iterations).
 */

import * as THREE from "three";
import {
  dentalMaterialProfiles,
  preparedBaseGingivaProfile,
  type ToothPresentation,
} from "./materialProfiles";

export const GINGIVA_NORMALS_CREASE_DEG = 40;
export const GINGIVA_NORMALS_RELAX_ITERATIONS = 6;

export interface GingivaNormalOptions {
  creaseDeg?: number;
  relaxIterations?: number;
}

/** Weld triangle-soup corners by exact float position; vertex ids by first appearance. */
export function weldCorners(positions: Float32Array, cornerCount: number): Uint32Array {
  let size = 1;
  while (size < cornerCount * 2) size <<= 1;
  const mask = size - 1;
  const table = new Int32Array(size).fill(-1);
  const bits = new Uint32Array(1);
  const asFloat = new Float32Array(bits.buffer);
  const first = new Int32Array(cornerCount); // corner index of the first occurrence per vertex id
  const ids = new Uint32Array(cornerCount);
  let vertexCount = 0;
  const hashOf = (corner: number): number => {
    let hash = 0x811c9dc5;
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[corner * 3 + axis]!;
      asFloat[0] = value === 0 ? 0 : value; // -0 and +0 are the same position
      hash = Math.imul(hash ^ bits[0]!, 0x01000193);
      hash ^= hash >>> 15;
    }
    return hash;
  };
  for (let corner = 0; corner < cornerCount; corner += 1) {
    let slot = hashOf(corner) & mask;
    for (;;) {
      const entry = table[slot]!;
      if (entry === -1) {
        table[slot] = vertexCount;
        first[vertexCount] = corner;
        ids[corner] = vertexCount;
        vertexCount += 1;
        break;
      }
      const other = first[entry]!;
      if (
        positions[other * 3] === positions[corner * 3] &&
        positions[other * 3 + 1] === positions[corner * 3 + 1] &&
        positions[other * 3 + 2] === positions[corner * 3 + 2]
      ) {
        ids[corner] = entry;
        break;
      }
      slot = (slot + 1) & mask;
    }
  }
  return ids;
}

/**
 * Per-corner smoothed shading normals for a non-indexed triangle soup (9 floats per face).
 * Returns a Float32Array of the same length (unit normals), or null for invalid input.
 */
export function smoothedBaseNormals(
  positions: ArrayLike<number>,
  options: GingivaNormalOptions = {},
): Float32Array | null {
  const creaseDeg = options.creaseDeg ?? GINGIVA_NORMALS_CREASE_DEG;
  const iterations = options.relaxIterations ?? GINGIVA_NORMALS_RELAX_ITERATIONS;
  if (!Number.isFinite(creaseDeg) || creaseDeg <= 0 || creaseDeg >= 180) return null;
  if (!Number.isInteger(iterations) || iterations < 0 || iterations > 32) return null;
  if (positions.length < 9 || positions.length % 9 !== 0) return null;
  const pos = positions instanceof Float32Array ? positions : Float32Array.from(positions);
  for (let index = 0; index < pos.length; index += 1) {
    if (!Number.isFinite(pos[index]!)) return null;
  }
  const faceCount = pos.length / 9;
  const cornerCount = faceCount * 3;
  const ids = weldCorners(pos, cornerCount);
  let vertexCount = 0;
  for (let corner = 0; corner < cornerCount; corner += 1) {
    if (ids[corner]! >= vertexCount) vertexCount = ids[corner]! + 1;
  }
  const cosCrease = Math.cos((creaseDeg * Math.PI) / 180);

  // Face normals (cross-product orientation, i.e. the winding three.js uses) and areas.
  const faceNormal = new Float64Array(faceCount * 3);
  const faceArea = new Float64Array(faceCount);
  for (let face = 0; face < faceCount; face += 1) {
    const o = face * 9;
    const ux = pos[o + 3]! - pos[o]!;
    const uy = pos[o + 4]! - pos[o + 1]!;
    const uz = pos[o + 5]! - pos[o + 2]!;
    const vx = pos[o + 6]! - pos[o]!;
    const vy = pos[o + 7]! - pos[o + 1]!;
    const vz = pos[o + 8]! - pos[o + 2]!;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    const length = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (length > 1e-30) {
      faceNormal[face * 3] = nx / length;
      faceNormal[face * 3 + 1] = ny / length;
      faceNormal[face * 3 + 2] = nz / length;
    }
    faceArea[face] = length / 2;
  }

  const unitInto = (target: Float64Array, index: number): void => {
    const x = target[index * 3]!;
    const y = target[index * 3 + 1]!;
    const z = target[index * 3 + 2]!;
    const length = Math.sqrt(x * x + y * y + z * z);
    if (length > 1e-30) {
      target[index * 3] = x / length;
      target[index * 3 + 1] = y / length;
      target[index * 3 + 2] = z / length;
    } else {
      target[index * 3] = 0;
      target[index * 3 + 1] = 0;
      target[index * 3 + 2] = 0;
    }
  };

  // Pass 1: area-weighted all-around reference normal per vertex.
  const reference = new Float64Array(vertexCount * 3);
  for (let face = 0; face < faceCount; face += 1) {
    const weight = faceArea[face]!;
    for (let k = 0; k < 3; k += 1) {
      const vertex = ids[face * 3 + k]!;
      reference[vertex * 3] += faceNormal[face * 3]! * weight;
      reference[vertex * 3 + 1] += faceNormal[face * 3 + 1]! * weight;
      reference[vertex * 3 + 2] += faceNormal[face * 3 + 2]! * weight;
    }
  }
  for (let vertex = 0; vertex < vertexCount; vertex += 1) unitInto(reference, vertex);

  // Pass 2: re-average using only faces within the crease angle of the reference.
  const smooth = new Float64Array(vertexCount * 3);
  for (let face = 0; face < faceCount; face += 1) {
    const weight = faceArea[face]!;
    if (!(weight > 0)) continue;
    for (let k = 0; k < 3; k += 1) {
      const vertex = ids[face * 3 + k]!;
      const dot =
        faceNormal[face * 3]! * reference[vertex * 3]! +
        faceNormal[face * 3 + 1]! * reference[vertex * 3 + 1]! +
        faceNormal[face * 3 + 2]! * reference[vertex * 3 + 2]!;
      if (dot <= cosCrease) continue;
      smooth[vertex * 3] += faceNormal[face * 3]! * weight;
      smooth[vertex * 3 + 1] += faceNormal[face * 3 + 1]! * weight;
      smooth[vertex * 3 + 2] += faceNormal[face * 3 + 2]! * weight;
    }
  }
  let vertexNormal = new Float64Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const x = smooth[vertex * 3]!;
    const y = smooth[vertex * 3 + 1]!;
    const z = smooth[vertex * 3 + 2]!;
    const use = x * x + y * y + z * z > 0 ? smooth : reference;
    vertexNormal[vertex * 3] = use[vertex * 3]!;
    vertexNormal[vertex * 3 + 1] = use[vertex * 3 + 1]!;
    vertexNormal[vertex * 3 + 2] = use[vertex * 3 + 2]!;
    unitInto(vertexNormal, vertex);
  }

  // Crease-gated Laplacian relax of the normal field over unique mesh edges (Jacobi update).
  if (iterations > 0) {
    const keys = new Float64Array(faceCount * 3);
    for (let face = 0; face < faceCount; face += 1) {
      for (let k = 0; k < 3; k += 1) {
        const a = ids[face * 3 + k]!;
        const b = ids[face * 3 + ((k + 1) % 3)]!;
        keys[face * 3 + k] = Math.min(a, b) * vertexCount + Math.max(a, b);
      }
    }
    keys.sort();
    const edgeA: number[] = [];
    const edgeB: number[] = [];
    for (let index = 0; index < keys.length; index += 1) {
      if (index > 0 && keys[index] === keys[index - 1]) continue;
      const key = keys[index]!;
      const a = Math.floor(key / vertexCount);
      edgeA.push(a);
      edgeB.push(key - a * vertexCount);
    }
    const sums = new Float64Array(vertexCount * 3);
    const counts = new Float64Array(vertexCount);
    for (let iteration = 0; iteration < iterations; iteration += 1) {
      sums.fill(0);
      counts.fill(0);
      for (let edge = 0; edge < edgeA.length; edge += 1) {
        const a = edgeA[edge]!;
        const b = edgeB[edge]!;
        const dot =
          vertexNormal[a * 3]! * vertexNormal[b * 3]! +
          vertexNormal[a * 3 + 1]! * vertexNormal[b * 3 + 1]! +
          vertexNormal[a * 3 + 2]! * vertexNormal[b * 3 + 2]!;
        if (dot <= cosCrease) continue;
        for (let axis = 0; axis < 3; axis += 1) {
          sums[a * 3 + axis] += vertexNormal[b * 3 + axis]!;
          sums[b * 3 + axis] += vertexNormal[a * 3 + axis]!;
        }
        counts[a] += 1;
        counts[b] += 1;
      }
      const next = new Float64Array(vertexCount * 3);
      for (let vertex = 0; vertex < vertexCount; vertex += 1) {
        const divisor = Math.max(counts[vertex]!, 1);
        for (let axis = 0; axis < 3; axis += 1) {
          next[vertex * 3 + axis] =
            vertexNormal[vertex * 3 + axis]! + sums[vertex * 3 + axis]! / divisor;
        }
        unitInto(next, vertex);
      }
      vertexNormal = next;
    }
  }

  // Per-corner output. A corner whose vertex normal lies beyond the crease angle of its own face
  // keeps the facet normal, so meaningful creases (skirt rim, base edge) stay sharp.
  const out = new Float32Array(pos.length);
  for (let face = 0; face < faceCount; face += 1) {
    const fx = faceNormal[face * 3]!;
    const fy = faceNormal[face * 3 + 1]!;
    const fz = faceNormal[face * 3 + 2]!;
    for (let k = 0; k < 3; k += 1) {
      const vertex = ids[face * 3 + k]!;
      const nx = vertexNormal[vertex * 3]!;
      const ny = vertexNormal[vertex * 3 + 1]!;
      const nz = vertexNormal[vertex * 3 + 2]!;
      const keepFacet = fx * nx + fy * ny + fz * nz <= cosCrease;
      const at = face * 9 + k * 3;
      out[at] = keepFacet ? fx : nx;
      out[at + 1] = keepFacet ? fy : ny;
      out[at + 2] = keepFacet ? fz : nz;
    }
  }
  for (let index = 0; index < out.length; index += 1) {
    if (!Number.isFinite(out[index]!)) return null;
  }
  return out;
}

const normalCache = new WeakMap<ArrayBuffer, Float32Array | null>();

/**
 * Smoothed shading normals for one base buffer, computed once per ArrayBuffer. Null means the
 * caller must keep the existing normals (invalid geometry); the failure is remembered so a
 * broken base is not recomputed on every scene rebuild.
 */
export function smoothedBaseNormalsFor(
  buffer: ArrayBuffer,
  positions: ArrayLike<number>,
  options?: GingivaNormalOptions,
): Float32Array | null {
  if (normalCache.has(buffer)) return normalCache.get(buffer) ?? null;
  let normals: Float32Array | null = null;
  try {
    normals = smoothedBaseNormals(positions, options);
  } catch {
    normals = null;
  }
  normalCache.set(buffer, normals);
  return normals;
}

/**
 * Replace only the `normal` attribute of a (cloned) base geometry with the smoothed shading
 * normals. Positions, index and every other attribute are left exactly as they were. Returns
 * false, leaving the geometry untouched, when the geometry is not a plain triangle soup or the
 * computation fails.
 *
 * `key` is the base ArrayBuffer the geometry was parsed from; it keys the per-buffer cache.
 */
export function applySmoothedBaseNormals(geometry: THREE.BufferGeometry, key: ArrayBuffer): boolean {
  try {
    const position = geometry.getAttribute("position");
    if (!position || position.itemSize !== 3 || geometry.getIndex()) return false;
    if (position.count < 3 || position.count % 3 !== 0) return false;
    const source = position.array;
    if (!(source instanceof Float32Array)) return false;
    const normals = smoothedBaseNormalsFor(key, source);
    if (!normals || normals.length !== source.length) return false;
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals.slice(), 3));
    return true;
  } catch {
    return false;
  }
}

export type PreparedBaseNormalState = "standard" | "smoothed" | "fallback";

export function resolveGingivaPresentationProfile(
  source: "real" | "synthetic",
  preparedBaseProfile?: Readonly<THREE.MeshStandardMaterialParameters>,
): Readonly<THREE.MeshStandardMaterialParameters> {
  if (preparedBaseProfile) return preparedBaseProfile;
  return source === "real"
    ? dentalMaterialProfiles.gingivaReal
    : dentalMaterialProfiles.gingivaVisualization;
}

/**
 * Material + normals for the accepted prepared base. Verify gets the coral profile and the
 * smoothed normals together; if the normals cannot be produced, the base keeps today's
 * `gingivaReal` material and facet normals. Every other screen is returned unchanged.
 */
export function resolvePreparedBaseShading(
  geometry: THREE.BufferGeometry,
  key: ArrayBuffer,
  presentation: ToothPresentation,
): { profile: Readonly<THREE.MeshStandardMaterialParameters>; state: PreparedBaseNormalState } {
  if (presentation !== "verify") {
    return { profile: dentalMaterialProfiles.gingivaReal, state: "standard" };
  }
  if (!applySmoothedBaseNormals(geometry, key)) {
    return { profile: dentalMaterialProfiles.gingivaReal, state: "fallback" };
  }
  return { profile: preparedBaseGingivaProfile("verify"), state: "smoothed" };
}
