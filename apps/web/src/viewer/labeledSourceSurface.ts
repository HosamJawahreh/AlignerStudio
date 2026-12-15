/**
 * UX-2R v5 — ORIGINAL_SOURCE_LABELED presentation helpers.
 * Geometry is the original scan; colors are PRESENTATION_ONLY.
 * v7 adds optional cervicalBoundaryCurves (presentation-only).
 */

import * as THREE from "three";
import type { CervicalBoundaryCurvePackage } from "./cervicalBoundaryPresentation";

export interface LabeledSourceArch {
  arch: "upper" | "lower";
  vertices: Array<[number, number, number] | number[]>;
  faces: Array<[number, number, number] | number[]>;
  /** Per-vertex instance labels: -1 gingiva, >=0 tooth (CLINICAL — immutable). */
  vertexLabels: number[];
  /** Exact source-face labels when available; -1 gingiva, -2 uncertain, >=0 tooth. */
  faceLabels?: number[];
  sourceFaceIndices?: number[];
  observedGingivaFaceIndices?: number[];
  /**
   * PRESENTATION_ONLY cervical-smoothed labels for coloring.
   * Never replaces clinical vertexLabels for picking identity / truth.
   */
  presentationVertexLabels?: number[];
  /**
   * PRESENTATION_DENTAL_MODEL positions (DERIVED_GEOMETRY).
   * When present, the viewer renders these instead of raw scan vertices.
   * Clinical `vertices` remain the immutable source.
   */
  presentationVertices?: Array<[number, number, number] | number[]>;
  /** Optional presentation-only boundary field in [0,1] */
  boundaryField?: number[];
  /**
   * PRESENTATION_ONLY keep-face mask (same length as faces).
   * When present, hidden faces are omitted from the index buffer only —
   * source vertices/faces arrays remain complete.
   */
  visibleFaceMask?: boolean[];
  /** UX-2R v7/v8: derived cervical TG boundary curves (PRESENTATION_ONLY). */
  cervicalBoundaryCurves?: CervicalBoundaryCurvePackage | null;
  /** flat | interpolate | boundary_aa */
  presentationBoundary?: "flat" | "interpolate" | "boundary_aa" | "boundary_field";
  geometryClass?: string;
  presentationTruthState?: string;
  presentationMethod?: string;
  sourceSha?: string;
  truthState?: string;
  geometryDelta?: number;
}

/** Hide a doctor-reviewed excess segment in the derived view without changing source labels. */
export function maskReviewedSourceInstances(
  arches: readonly LabeledSourceArch[] | null | undefined,
  excludedIds: Partial<Record<"upper" | "lower", number>>,
): readonly LabeledSourceArch[] | null {
  if (!arches) return null;
  if (excludedIds.upper === undefined && excludedIds.lower === undefined) return arches;
  return arches.map((arch) => {
    const excluded = excludedIds[arch.arch];
    if (excluded === undefined || arch.faceLabels?.length !== arch.faces.length) return arch;
    return {
      ...arch,
      visibleFaceMask: arch.faces.map((_, index) =>
        arch.visibleFaceMask?.[index] !== false && arch.faceLabels?.[index] !== excluded,
      ),
    };
  });
}

export interface ObservedGingivaSurface {
  /** Detached presentation buffers; never aliases source scan arrays. */
  positions: Float32Array;
  /** Unmodified coordinates copied from the source scan for audit/lineage. */
  sourcePositions: Float32Array;
  indices: Uint32Array;
  /** Index into the original vertex/face arrays for every extracted element. */
  sourceVertexIndices: Uint32Array;
  sourceFaceIndices: Uint32Array;
  vertexCount: number;
  faceCount: number;
  excludedMixedLabelFaces: number;
  excludedUnknownLabelFaces: number;
  invalidFaces: number;
  provenance: "observed_source_faces" | "unknown";
}

/**
 * Extract only observed faces whose three source vertices are explicitly labelled
 * gingiva. Mixed tooth/gingiva faces are retained in the source surface as uncertain
 * boundary evidence. Positions and indices are newly allocated and source identity is
 * recorded directly; this never fills gaps or changes segmentation labels.
 */
export function extractObservedGingivaSurface(
  vertices: readonly (readonly number[])[],
  faces: readonly (readonly number[])[],
  vertexLabels: readonly number[],
  displayPositions?: ArrayLike<number>,
  faceEvidence?: {
    labels?: readonly number[];
    sourceFaceIndices?: readonly number[];
    observedFaceIndices?: readonly number[];
  },
): ObservedGingivaSurface {
  const selectedFaces: number[] = [];
  const sourceVertices = new Set<number>();
  let excludedMixedLabelFaces = 0;
  let excludedUnknownLabelFaces = 0;
  let invalidFaces = 0;
  const exactFaceLabels = faceEvidence?.labels?.length === faces.length ? faceEvidence.labels : null;
  const exactSourceFaces = faceEvidence?.sourceFaceIndices?.length === faces.length
    ? faceEvidence.sourceFaceIndices
    : null;
  const observedFaceSet = faceEvidence?.observedFaceIndices
    ? new Set(faceEvidence.observedFaceIndices)
    : null;
  const exactSourceFaceSet = exactSourceFaces ? new Set(exactSourceFaces) : null;
  if (
    observedFaceSet &&
    (!exactSourceFaceSet || [...observedFaceSet].some((id) => !exactSourceFaceSet.has(id)))
  ) {
    invalidFaces += observedFaceSet.size;
  }
  for (let faceIndex = 0; faceIndex < faces.length; faceIndex += 1) {
    const face = faces[faceIndex]!;
    const ids = [Number(face[0]), Number(face[1]), Number(face[2])];
    if (
      ids.some((id) => !Number.isInteger(id) || id < 0 || id >= vertices.length) ||
      new Set(ids).size !== 3
    ) {
      invalidFaces += 1;
      continue;
    }
    const sourceFaceId = exactSourceFaces?.[faceIndex] ?? faceIndex;
    if (observedFaceSet && observedFaceSet.has(sourceFaceId)) {
      selectedFaces.push(faceIndex);
      ids.forEach((id) => sourceVertices.add(id));
      continue;
    }
    if (exactFaceLabels && exactFaceLabels[faceIndex] === -1) {
      selectedFaces.push(faceIndex);
      ids.forEach((id) => sourceVertices.add(id));
      continue;
    }
    if (exactFaceLabels && exactFaceLabels[faceIndex] === -2) {
      excludedUnknownLabelFaces += 1;
      continue;
    }
    if (exactFaceLabels && Number.isInteger(exactFaceLabels[faceIndex]) && exactFaceLabels[faceIndex]! >= 0) {
      // The exact source-face label is authoritative even when a shared vertex is
      // uncertain because its neighboring faces carry different labels.
      continue;
    }
    if (exactFaceLabels) {
      excludedUnknownLabelFaces += 1;
      continue;
    }
    if (ids.some((id) => vertexLabels[id] === undefined || !Number.isFinite(vertexLabels[id]))) {
      invalidFaces += 1;
      continue;
    }
    if (!exactFaceLabels && ids.every((id) => vertexLabels[id] === -1)) {
      selectedFaces.push(faceIndex);
      ids.forEach((id) => sourceVertices.add(id));
    } else if (ids.some((id) => vertexLabels[id] === -1)) {
      excludedMixedLabelFaces += 1;
    } else if (ids.some((id) => vertexLabels[id]! < 0 && vertexLabels[id] !== -1)) {
      excludedUnknownLabelFaces += 1;
    }
  }

  const sourceVertexIndices = Uint32Array.from([...sourceVertices].sort((a, b) => a - b));
  const remap = new Map<number, number>();
  sourceVertexIndices.forEach((sourceId, localId) => remap.set(sourceId, localId));
  const positions = new Float32Array(sourceVertexIndices.length * 3);
  const sourcePositions = new Float32Array(sourceVertexIndices.length * 3);
  for (let localId = 0; localId < sourceVertexIndices.length; localId += 1) {
    const sourceId = sourceVertexIndices[localId]!;
    const source = vertices[sourceId]!;
    for (let axis = 0; axis < 3; axis += 1) {
      const value = displayPositions && displayPositions.length === vertices.length * 3
        ? Number(displayPositions[sourceId * 3 + axis])
        : Number(source[axis]);
      positions[localId * 3 + axis] = Number.isFinite(value) ? value : 0;
      const rawValue = Number(source[axis]);
      sourcePositions[localId * 3 + axis] = Number.isFinite(rawValue) ? rawValue : 0;
    }
  }
  const indices = new Uint32Array(selectedFaces.length * 3);
  selectedFaces.forEach((sourceFaceId, localFaceId) => {
    const face = faces[sourceFaceId]!;
    for (let corner = 0; corner < 3; corner += 1) {
      indices[localFaceId * 3 + corner] = remap.get(Number(face[corner]))!;
    }
  });
  return {
    positions,
    sourcePositions,
    indices,
    sourceVertexIndices,
    sourceFaceIndices: Uint32Array.from(
      selectedFaces.map((faceId) => exactSourceFaces?.[faceId] ?? faceId),
    ),
    vertexCount: sourceVertexIndices.length,
    faceCount: selectedFaces.length,
    excludedMixedLabelFaces,
    excludedUnknownLabelFaces,
    invalidFaces,
    provenance: selectedFaces.length ? "observed_source_faces" : "unknown",
  };
}

/** Resolve render positions — presentation overlay preferred; source never mutated. */
export function resolveLabeledRenderVertices(
  arch: Pick<LabeledSourceArch, "vertices" | "presentationVertices">,
): Array<[number, number, number] | number[]> {
  const presentation = arch.presentationVertices;
  if (presentation && presentation.length > 0) {
    return presentation;
  }
  return arch.vertices;
}

/**
 * Resolve coloring labels — presentation cervical band preferred.
 * Clinical vertexLabels stay authoritative for picking / identity.
 */
export function resolveLabeledColorLabels(
  arch: Pick<LabeledSourceArch, "vertexLabels" | "presentationVertexLabels">,
): number[] {
  const presentation = arch.presentationVertexLabels;
  if (presentation && presentation.length === arch.vertexLabels.length) {
    return presentation;
  }
  return arch.vertexLabels;
}

/** Filter face list by PRESENTATION_ONLY keep mask (does not mutate source). */
export function facesForPresentationMask(
  faces: Array<[number, number, number] | number[]>,
  visibleFaceMask?: boolean[] | null,
): Array<[number, number, number] | number[]> {
  if (!visibleFaceMask || visibleFaceMask.length === 0) return faces;
  const out: Array<[number, number, number] | number[]> = [];
  for (let i = 0; i < faces.length; i += 1) {
    if (visibleFaceMask[i] !== false) out.push(faces[i]!);
  }
  return out;
}

/**
 * Taubin smooth only the interior of observed gingiva for viewport presentation.
 * Tooth vertices and every vertex on a tooth/gingiva or tooth/tooth boundary are
 * pinned, so the source scan, tooth geometry, and segmentation margins stay intact.
 */
interface GingivaSmoothingTopology {
  labels: readonly number[];
  vertexCount: number;
  offsets: Uint32Array;
  adjacent: Uint32Array;
  interior: Uint8Array;
}

const gingivaTopologyCache = new WeakMap<object, GingivaSmoothingTopology>();

export function smoothGingivaPresentationVertices(
  vertices: readonly (readonly number[])[],
  faces: readonly (readonly number[])[],
  labels: readonly number[],
  options: { iterations?: number; lambda?: number; mu?: number } = {},
): Array<[number, number, number]> {
  const flat = smoothGingivaPresentationBuffer(vertices, faces, labels, options);
  return Array.from({ length: flat.length / 3 }, (_, index) => [
    flat[index * 3]!,
    flat[index * 3 + 1]!,
    flat[index * 3 + 2]!,
  ]);
}

/** Flat-buffer variant used directly by Three.js to avoid per-vertex tuple allocation. */
export function smoothGingivaPresentationBuffer(
  vertices: readonly (readonly number[])[],
  faces: readonly (readonly number[])[],
  labels: readonly number[],
  options: { iterations?: number; lambda?: number; mu?: number } = {},
): Float32Array {
  const vertexCount = vertices.length;
  const original = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i += 1) {
    original[i * 3] = Number(vertices[i]?.[0]);
    original[i * 3 + 1] = Number(vertices[i]?.[1]);
    original[i * 3 + 2] = Number(vertices[i]?.[2]);
  }
  if (vertexCount !== labels.length || vertexCount === 0) return original;

  let topology = gingivaTopologyCache.get(faces as object);
  if (!topology || topology.labels !== labels || topology.vertexCount !== vertexCount) {
    // Numeric undirected-edge keys keep the temporary topology compact. The dental scans
    // are far below the 2^53 exact-integer limit for vertexCount².
    const keys = new Float64Array(faces.length * 3);
    let keyCount = 0;
    for (const face of faces) {
      const a = Number(face[0]);
      const b = Number(face[1]);
      const c = Number(face[2]);
      if (![a, b, c].every((id) => Number.isInteger(id) && id >= 0 && id < vertexCount)) continue;
      for (const [from, to] of [[a, b], [b, c], [c, a]]) {
        if (from === to) continue;
        const lo = Math.min(from, to);
        const hi = Math.max(from, to);
        keys[keyCount++] = lo * vertexCount + hi;
      }
    }
    const sorted = keys.subarray(0, keyCount);
    sorted.sort();
    const degrees = new Uint32Array(vertexCount);
    let uniqueEdges = 0;
    let previous = -1;
    for (let i = 0; i < sorted.length; i += 1) {
      const key = sorted[i]!;
      if (key === previous) continue;
      previous = key;
      const a = Math.floor(key / vertexCount);
      const b = key - a * vertexCount;
      degrees[a] += 1;
      degrees[b] += 1;
      uniqueEdges += 1;
    }
    const offsets = new Uint32Array(vertexCount + 1);
    for (let i = 0; i < vertexCount; i += 1) offsets[i + 1] = offsets[i]! + degrees[i]!;
    const adjacent = new Uint32Array(uniqueEdges * 2);
    const cursors = offsets.slice(0, vertexCount);
    previous = -1;
    for (let i = 0; i < sorted.length; i += 1) {
      const key = sorted[i]!;
      if (key === previous) continue;
      previous = key;
      const a = Math.floor(key / vertexCount);
      const b = key - a * vertexCount;
      adjacent[cursors[a]!] = b;
      cursors[a] += 1;
      adjacent[cursors[b]!] = a;
      cursors[b] += 1;
    }
    const interior = new Uint8Array(vertexCount);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      if (labels[vertex] !== -1) continue;
      let isInterior = true;
      for (let i = offsets[vertex]!; i < offsets[vertex + 1]!; i += 1) {
        if (labels[adjacent[i]!] !== -1) {
          isInterior = false;
          break;
        }
      }
      interior[vertex] = Number(isInterior && offsets[vertex] !== offsets[vertex + 1]);
    }
    topology = { labels, vertexCount, offsets, adjacent, interior };
    gingivaTopologyCache.set(faces as object, topology);
  }

  const iterations = Math.max(0, Math.min(12, Math.floor(options.iterations ?? 6)));
  if (iterations === 0) return original;
  const lambda = options.lambda ?? 0.42;
  const mu = options.mu ?? -0.44;
  let current = Float64Array.from(original);
  let next = new Float64Array(current.length);
  const pass = (factor: number) => {
    next.set(current);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      if (!topology!.interior[vertex]) continue;
      const begin = topology!.offsets[vertex]!;
      const end = topology!.offsets[vertex + 1]!;
      let x = 0;
      let y = 0;
      let z = 0;
      for (let i = begin; i < end; i += 1) {
        const offset = topology!.adjacent[i]! * 3;
        x += current[offset]!;
        y += current[offset + 1]!;
        z += current[offset + 2]!;
      }
      const degree = end - begin;
      const offset = vertex * 3;
      const px = current[offset]!;
      const py = current[offset + 1]!;
      const pz = current[offset + 2]!;
      next[offset] = px + (x / degree - px) * factor;
      next[offset + 1] = py + (y / degree - py) * factor;
      next[offset + 2] = pz + (z / degree - pz) * factor;
    }
    [current, next] = [next, current];
  };
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    pass(lambda);
    pass(mu);
  }
  return Float32Array.from(current);
}

/**
 * PRESENTATION_ONLY boundary strength from hard labels.
 * Marks vertices on tooth–gingiva or tooth–tooth label transitions.
 * Does not alter clinical labels — used only for soft edge darkening.
 */
export function buildPresentationBoundaryField(
  labels: readonly number[],
  faces: Array<[number, number, number] | number[]>,
): Float32Array {
  const field = new Float32Array(labels.length);
  for (const face of faces) {
    const a = Number(face[0]);
    const b = Number(face[1]);
    const c = Number(face[2]);
    if (![a, b, c].every((i) => Number.isFinite(i) && i >= 0 && i < labels.length)) continue;
    const la = labels[a] ?? -1;
    const lb = labels[b] ?? -1;
    const lc = labels[c] ?? -1;
    const tg =
      (la < 0) !== (lb < 0) || (la < 0) !== (lc < 0) || (lb < 0) !== (lc < 0);
    const tt =
      la >= 0 && lb >= 0 && la !== lb ||
      la >= 0 && lc >= 0 && la !== lc ||
      lb >= 0 && lc >= 0 && lb !== lc;
    if (!tg && !tt) continue;
    const strength = tg ? 1 : 0.55;
    field[a] = Math.max(field[a]!, strength);
    field[b] = Math.max(field[b]!, strength);
    field[c] = Math.max(field[c]!, strength);
  }
  // Two dilate passes via face adjacency for a continuous cervical band.
  let dilated = new Float32Array(field);
  for (let pass = 0; pass < 2; pass += 1) {
    const next = new Float32Array(dilated);
    for (const face of faces) {
      const ids = [Number(face[0]), Number(face[1]), Number(face[2])];
      if (!ids.every((i) => Number.isFinite(i) && i >= 0 && i < labels.length)) continue;
      const peak = Math.max(dilated[ids[0]!]!, dilated[ids[1]!]!, dilated[ids[2]!]!);
      if (peak <= 0) continue;
      for (const id of ids) {
        next[id] = Math.max(next[id]!, peak * (pass === 0 ? 0.55 : 0.35));
      }
    }
    dilated = next;
  }
  return dilated;
}

/** Resolve effective presentation boundary mode without inventing clinical data. */
export function resolveLabeledPresentationMode(
  arch: Pick<LabeledSourceArch, "presentationBoundary" | "boundaryField">,
  hasDerivedField: boolean,
): NonNullable<LabeledSourceArch["presentationBoundary"]> {
  if (arch.presentationBoundary === "flat") return "flat";
  if (arch.presentationBoundary === "boundary_aa") return "boundary_aa";
  if (arch.presentationBoundary === "boundary_field") return "boundary_field";
  if (hasDerivedField || (arch.boundaryField && arch.boundaryField.length > 0)) {
    return "boundary_field";
  }
  return "interpolate";
}

// Coral gingiva and cool porcelain enamel match the scan material profiles.
const GINGIVA = new THREE.Color(0xef817b);
const ENAMEL = new THREE.Color(0xdce2e4);
const ENAMEL_CALM = new THREE.Color(0xcbd5d9);
const ENAMEL_SELECTED = new THREE.Color(0xf0f3f4);
const BOUNDARY_SOFT = new THREE.Color(0xc46b65);
const UNCERTAIN_FACE = new THREE.Color(0xd59d3a);

/** Stable per-instance enamel tint (presentation only — not FDI). Near-uniform. */
export function enamelTintForInstance(instanceId: number): THREE.Color {
  const c = ENAMEL.clone();
  // Subtle unit separation — never rainbow partitions.
  c.offsetHSL(((instanceId % 5) - 2) * 0.002, 0.01, ((instanceId % 3) - 1) * 0.006);
  return c;
}

export function buildLabeledSourceColors(
  labels: number[],
  options?: {
    mode?: LabeledSourceArch["presentationBoundary"];
    boundaryField?: ArrayLike<number>;
    isolatedInstanceId?: number | null;
    selectedInstanceId?: number | null;
    hoveredInstanceId?: number | null;
  },
): Float32Array {
  const mode = options?.mode ?? "interpolate";
  const boundaryField = options?.boundaryField;
  const isolatedInstanceId = options?.isolatedInstanceId ?? null;
  const selectedInstanceId = options?.selectedInstanceId ?? null;
  const hoveredInstanceId = options?.hoveredInstanceId ?? null;
  const colors = new Float32Array(labels.length * 3);
  const tmp = new THREE.Color();
  const enamelTints = new Map<number, THREE.Color>();
  for (let i = 0; i < labels.length; i += 1) {
    const lab = labels[i] ?? -1;
    let color: THREE.Color;
    if (lab === -2) {
      color = UNCERTAIN_FACE;
    } else if (lab < 0) {
      color = GINGIVA;
    } else if (isolatedInstanceId != null && lab !== isolatedInstanceId) {
      color = ENAMEL_CALM;
    } else if (selectedInstanceId != null && lab === selectedInstanceId) {
      color = ENAMEL_SELECTED;
    } else if (selectedInstanceId != null && lab !== selectedInstanceId) {
      color = ENAMEL_CALM;
    } else if (hoveredInstanceId != null && lab === hoveredInstanceId) {
      tmp.copy(ENAMEL).lerp(ENAMEL_SELECTED, 0.35);
      color = tmp;
    } else {
      let tint = enamelTints.get(lab);
      if (!tint) {
        tint = enamelTintForInstance(lab);
        enamelTints.set(lab, tint);
      }
      color = tint;
    }
    if (mode === "boundary_aa" || mode === "boundary_field") {
      const b = boundaryField?.[i] ?? 0;
      if (b > 0.08) {
        // Soft cervical band — continuous gingival-margin read without remeshing.
        tmp.copy(color).lerp(BOUNDARY_SOFT, Math.min(0.78, b * 0.85));
        color = tmp;
      }
    }
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }
  return colors;
}

/** Resolve tooth instance id from a face hit on a labeled-source mesh. */
export function instanceIdFromLabeledFaceHit(input: {
  faceIndex: number | null | undefined;
  indexAttr: { getX: (index: number) => number } | null | undefined;
  vertexLabels: readonly number[] | null | undefined;
}): number | null {
  const { faceIndex, indexAttr, vertexLabels } = input;
  if (
    faceIndex == null ||
    faceIndex < 0 ||
    !indexAttr ||
    !vertexLabels ||
    vertexLabels.length === 0
  ) {
    return null;
  }
  const i0 = indexAttr.getX(faceIndex * 3);
  const i1 = indexAttr.getX(faceIndex * 3 + 1);
  const i2 = indexAttr.getX(faceIndex * 3 + 2);
  const votes = [vertexLabels[i0], vertexLabels[i1], vertexLabels[i2]].filter(
    (v): v is number => typeof v === "number" && v >= 0,
  );
  if (votes.length === 0) return null;
  // Majority tooth label on the face.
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
  return best;
}
