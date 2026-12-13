/**
 * Edit Scans prepared-base edge transition (render-time `normal` attribute, PRESENTATION ONLY).
 *
 * The automatic Extrude adds a coarse base wall next to the fine scan surface. Drawn with flat
 * per-facet normals the wall reads as faceted slab and the seam as a hard line. This softens only
 * the shading of a bounded band: every face the preparation added (base wall, floor, seam strip)
 * plus a few rings of scan faces next to them. It reuses the validated crease-aware smoothing
 * (`smoothedBaseNormals`), so real creases such as the floor rim stay sharp.
 *
 * Contract (enforced by tests):
 * - positions, topology and the source scan are never modified; only a new normal array is built;
 * - faces outside the band keep their existing normals bit for bit (teeth, gingival margin);
 * - faces whose three corners are unchanged source vertices count as scan, the rest as added;
 * - any doubt (no added faces, implausibly many, invalid input) returns null and the caller keeps
 *   today's normals.
 */

import type * as THREE from "three";
import { smoothedBaseNormals, weldCorners } from "./gingivaShading";

/** Rings of scan faces (≈0.2 mm each) blended next to the added base faces. */
export const EDGE_TRANSITION_RINGS = 3;
/** More added faces than this share means the source does not match the prepared mesh. */
export const EDGE_TRANSITION_MAX_ADDED_SHARE = 0.6;

export interface EdgeTransitionResult {
  normals: Float32Array;
  faceCount: number;
  addedFaces: number;
  bandFaces: number;
}

function sourcePositionSet(source: Float32Array): (x: number, y: number, z: number) => boolean {
  const cornerCount = source.length / 3;
  let size = 1;
  while (size < cornerCount * 2) size <<= 1;
  const mask = size - 1;
  const table = new Int32Array(size).fill(-1);
  const bits = new Uint32Array(1);
  const asFloat = new Float32Array(bits.buffer);
  const hash = (x: number, y: number, z: number): number => {
    let h = 0x811c9dc5;
    for (const value of [x, y, z]) {
      asFloat[0] = value === 0 ? 0 : value;
      h = Math.imul(h ^ bits[0]!, 0x01000193);
      h ^= h >>> 15;
    }
    return h;
  };
  const same = (corner: number, x: number, y: number, z: number): boolean =>
    source[corner * 3] === x && source[corner * 3 + 1] === y && source[corner * 3 + 2] === z;
  for (let corner = 0; corner < cornerCount; corner += 1) {
    const x = source[corner * 3]!;
    const y = source[corner * 3 + 1]!;
    const z = source[corner * 3 + 2]!;
    let slot = hash(x, y, z) & mask;
    for (;;) {
      const entry = table[slot]!;
      if (entry === -1) {
        table[slot] = corner;
        break;
      }
      if (same(entry, x, y, z)) break;
      slot = (slot + 1) & mask;
    }
  }
  return (x, y, z) => {
    const fx = Math.fround(x);
    const fy = Math.fround(y);
    const fz = Math.fround(z);
    let slot = hash(fx, fy, fz) & mask;
    for (;;) {
      const entry = table[slot]!;
      if (entry === -1) return false;
      if (same(entry, fx, fy, fz)) return true;
      slot = (slot + 1) & mask;
    }
  };
}

/**
 * Transition normals for a prepared triangle soup. `existingNormals` are today's per-corner
 * normals (kept outside the band); `source` is the uploaded scan's triangle soup.
 */
export function preparedEdgeTransitionNormals(
  prepared: Float32Array,
  existingNormals: Float32Array,
  source: Float32Array,
  rings: number = EDGE_TRANSITION_RINGS,
): EdgeTransitionResult | null {
  if (prepared.length < 9 || prepared.length % 9 !== 0) return null;
  if (existingNormals.length !== prepared.length) return null;
  if (source.length < 9 || source.length % 9 !== 0) return null;
  if (!Number.isInteger(rings) || rings < 0 || rings > 8) return null;
  const faceCount = prepared.length / 9;
  const cornerCount = faceCount * 3;
  const ids = weldCorners(prepared, cornerCount);
  let vertexCount = 0;
  for (let corner = 0; corner < cornerCount; corner += 1) {
    if (ids[corner]! >= vertexCount) vertexCount = ids[corner]! + 1;
  }
  const inSource = sourcePositionSet(source);
  const isSourceVertex = new Uint8Array(vertexCount);
  const checked = new Uint8Array(vertexCount);
  for (let corner = 0; corner < cornerCount; corner += 1) {
    const vertex = ids[corner]!;
    if (checked[vertex]) continue;
    checked[vertex] = 1;
    isSourceVertex[vertex] = inSource(prepared[corner * 3]!, prepared[corner * 3 + 1]!, prepared[corner * 3 + 2]!) ? 1 : 0;
  }
  const inBand = new Uint8Array(faceCount);
  const bandVertex = new Uint8Array(vertexCount);
  let addedFaces = 0;
  for (let face = 0; face < faceCount; face += 1) {
    const a = ids[face * 3]!;
    const b = ids[face * 3 + 1]!;
    const c = ids[face * 3 + 2]!;
    if (!isSourceVertex[a] || !isSourceVertex[b] || !isSourceVertex[c]) {
      inBand[face] = 1;
      addedFaces += 1;
      bandVertex[a] = 1;
      bandVertex[b] = 1;
      bandVertex[c] = 1;
    }
  }
  if (addedFaces === 0 || addedFaces / faceCount > EDGE_TRANSITION_MAX_ADDED_SHARE) return null;
  for (let ring = 0; ring < rings; ring += 1) {
    const grow: number[] = [];
    for (let face = 0; face < faceCount; face += 1) {
      if (inBand[face]) continue;
      if (bandVertex[ids[face * 3]!] || bandVertex[ids[face * 3 + 1]!] || bandVertex[ids[face * 3 + 2]!]) {
        grow.push(face);
      }
    }
    for (const face of grow) {
      inBand[face] = 1;
      bandVertex[ids[face * 3]!] = 1;
      bandVertex[ids[face * 3 + 1]!] = 1;
      bandVertex[ids[face * 3 + 2]!] = 1;
    }
  }
  const smoothed = smoothedBaseNormals(prepared);
  if (!smoothed) return null;
  const normals = existingNormals.slice();
  let bandFaces = 0;
  for (let face = 0; face < faceCount; face += 1) {
    if (!inBand[face]) continue;
    bandFaces += 1;
    normals.set(smoothed.subarray(face * 9, face * 9 + 9), face * 9);
  }
  return { normals, faceCount, addedFaces, bandFaces };
}

const transitionCache = new WeakMap<ArrayBuffer, WeakMap<ArrayBuffer, EdgeTransitionResult | null>>();

/**
 * Replace only the `normal` attribute of a cloned prepared-scan geometry with transition normals.
 * Keyed per (prepared buffer, source buffer). Returns the result, or null leaving the geometry as is.
 */
export function applyPreparedEdgeTransition(
  geometry: THREE.BufferGeometry,
  preparedKey: ArrayBuffer,
  sourceKey: ArrayBuffer,
  sourceGeometry: THREE.BufferGeometry,
  makeAttribute: (array: Float32Array) => THREE.BufferAttribute,
): EdgeTransitionResult | null {
  try {
    const position = geometry.getAttribute("position");
    const normal = geometry.getAttribute("normal");
    const sourcePosition = sourceGeometry.getAttribute("position");
    if (!position || !normal || !sourcePosition || geometry.getIndex() || sourceGeometry.getIndex()) return null;
    if (!(position.array instanceof Float32Array) || !(normal.array instanceof Float32Array)) return null;
    if (!(sourcePosition.array instanceof Float32Array)) return null;
    let perSource = transitionCache.get(preparedKey);
    if (!perSource) {
      perSource = new WeakMap();
      transitionCache.set(preparedKey, perSource);
    }
    let result = perSource.get(sourceKey);
    if (result === undefined) {
      result = preparedEdgeTransitionNormals(position.array, normal.array, sourcePosition.array);
      perSource.set(sourceKey, result);
    }
    if (!result || result.normals.length !== position.array.length) return null;
    geometry.setAttribute("normal", makeAttribute(result.normals.slice()));
    return result;
  } catch {
    return null;
  }
}
