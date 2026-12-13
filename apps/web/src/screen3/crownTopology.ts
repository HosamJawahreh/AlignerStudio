import { DataProvenance } from "@alignerstudio/contracts";
import { ShapeUtils, Vector2, Vector3 } from "three";
import type { CrownGeometry } from "./geometryCache";

type DisplayCapSource = Pick<
  CrownGeometry,
  "toothRef" | "vertexCount" | "faceCount" | "positions" | "index"
>;

export interface ExperimentalDisplayCap {
  positions: Float32Array;
  index: Uint32Array;
  sourceVertexIndices: Uint32Array;
  provenance: typeof DataProvenance.Experimental;
}

export type ExperimentalDisplayCapStatus =
  | { state: "created"; boundaryLoopCount: 1 }
  | { state: "not_required"; boundaryLoopCount: 0 }
  | {
      state: "unavailable";
      boundaryLoopCount: number;
      reason:
        | "invalid_geometry"
        | "non_manifold_surface"
        | "boundary_not_simple"
        | "multiple_boundary_loops"
        | "degenerate_boundary"
        | "self_intersecting_boundary"
        | "triangulation_failed";
    };

export type ExperimentalDisplayCapResult =
  | { state: "created"; cap: ExperimentalDisplayCap; boundaryLoopCount: 1 }
  | { state: "not_required"; boundaryLoopCount: 0 }
  | Extract<ExperimentalDisplayCapStatus, { state: "unavailable" }>;

export interface CrownTopology {
  faceCount: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  connectedComponents: number;
  state: "INDEX_CLOSED" | "OPEN_OR_NONMANIFOLD";
  displayCap: ExperimentalDisplayCapStatus;
}

interface EdgeUse {
  firstFace: number;
  count: number;
}

interface BoundaryEdge {
  a: number;
  b: number;
  key: string;
}

const displayCapCache = new WeakMap<object, ExperimentalDisplayCapResult>();

function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, 0));
}

function edgeKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function isSelfIntersecting(points: readonly Vector2[]): boolean {
  const orient = (a: Vector2, b: Vector2, c: Vector2) =>
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  const onSegment = (a: Vector2, b: Vector2, point: Vector2) =>
    point.x >= Math.min(a.x, b.x) &&
    point.x <= Math.max(a.x, b.x) &&
    point.y >= Math.min(a.y, b.y) &&
    point.y <= Math.max(a.y, b.y);
  const intersects = (a: Vector2, b: Vector2, c: Vector2, d: Vector2) => {
    const abC = orient(a, b, c);
    const abD = orient(a, b, d);
    const cdA = orient(c, d, a);
    const cdB = orient(c, d, b);
    if (abC > 0 !== abD > 0 && cdA > 0 !== cdB > 0) return true;
    return (
      (abC === 0 && onSegment(a, b, c)) ||
      (abD === 0 && onSegment(a, b, d)) ||
      (cdA === 0 && onSegment(c, d, a)) ||
      (cdB === 0 && onSegment(c, d, b))
    );
  };

  for (let first = 0; first < points.length; first += 1) {
    const firstNext = (first + 1) % points.length;
    for (let second = first + 1; second < points.length; second += 1) {
      const secondNext = (second + 1) % points.length;
      if (first === second || firstNext === second || secondNext === first) continue;
      if (first === 0 && secondNext === 0) {
        continue;
      }
      if (intersects(points[first], points[firstNext], points[second], points[secondNext])) {
        return true;
      }
    }
  }
  return false;
}

function unavailable(
  reason: Extract<ExperimentalDisplayCapResult, { state: "unavailable" }>["reason"],
  boundaryLoopCount = 0,
): ExperimentalDisplayCapResult {
  return { state: "unavailable", reason, boundaryLoopCount };
}

/**
 * Builds a presentation-only cap for one verified simple boundary loop. The generated
 * triangles have no source-face mapping and must never be used for analysis or export.
 */
export function experimentalDisplayCapFor(crown: DisplayCapSource): ExperimentalDisplayCapResult {
  const cached = displayCapCache.get(crown);
  if (cached) return cached;

  const save = (result: ExperimentalDisplayCapResult) => {
    displayCapCache.set(crown, result);
    return result;
  };
  if (
    crown.positions.length !== crown.vertexCount * 3 ||
    crown.index.length !== crown.faceCount * 3 ||
    crown.faceCount < 1 ||
    crown.vertexCount < 3
  ) {
    return save(unavailable("invalid_geometry"));
  }

  const edges = new Map<string, EdgeUse>();
  for (let face = 0; face < crown.faceCount; face += 1) {
    const offset = face * 3;
    const a = crown.index[offset];
    const b = crown.index[offset + 1];
    const c = crown.index[offset + 2];
    if (a >= crown.vertexCount || b >= crown.vertexCount || c >= crown.vertexCount) {
      return save(unavailable("invalid_geometry"));
    }
    for (const [from, to] of [
      [a, b],
      [b, c],
      [c, a],
    ] as const) {
      const key = edgeKey(from, to);
      const previous = edges.get(key);
      if (previous) previous.count += 1;
      else edges.set(key, { firstFace: face, count: 1 });
    }
  }

  const boundaryEdges: BoundaryEdge[] = [];
  for (const [key, use] of edges) {
    if (use.count > 2) return save(unavailable("non_manifold_surface"));
    if (use.count !== 1) continue;
    const [a, b] = key.split(":").map(Number);
    boundaryEdges.push({ a, b, key });
  }
  if (boundaryEdges.length === 0) return save({ state: "not_required", boundaryLoopCount: 0 });

  const adjacency = new Map<number, number[]>();
  for (const { a, b } of boundaryEdges) {
    adjacency.set(a, [...(adjacency.get(a) ?? []), b]);
    adjacency.set(b, [...(adjacency.get(b) ?? []), a]);
  }
  if ([...adjacency.values()].some((neighbors) => neighbors.length !== 2)) {
    return save(unavailable("boundary_not_simple"));
  }

  const visited = new Set<string>();
  const loops: number[][] = [];
  for (const firstEdge of boundaryEdges) {
    if (visited.has(firstEdge.key)) continue;
    const loop = [firstEdge.a];
    let previous = firstEdge.a;
    let current = firstEdge.b;
    visited.add(firstEdge.key);
    const loopVertices = new Set(loop);

    while (current !== loop[0]) {
      if (loopVertices.has(current)) return save(unavailable("boundary_not_simple", loops.length));
      loop.push(current);
      loopVertices.add(current);
      const neighbors = adjacency.get(current);
      if (!neighbors || neighbors.length !== 2) {
        return save(unavailable("boundary_not_simple", loops.length));
      }
      const next = neighbors[0] === previous ? neighbors[1] : neighbors[0];
      const nextKey = edgeKey(current, next);
      if (visited.has(nextKey)) return save(unavailable("boundary_not_simple", loops.length));
      visited.add(nextKey);
      previous = current;
      current = next;
    }
    loops.push(loop);
  }

  if (loops.length !== 1) return save(unavailable("multiple_boundary_loops", loops.length));
  const loop = loops[0];
  if (loop.length < 3) return save(unavailable("degenerate_boundary", loops.length));

  const points3 = loop.map(
    (vertex) =>
      new Vector3(
        crown.positions[vertex * 3],
        crown.positions[vertex * 3 + 1],
        crown.positions[vertex * 3 + 2],
      ),
  );
  if (points3.some((point) => !Number.isFinite(point.x + point.y + point.z))) {
    return save(unavailable("invalid_geometry", loops.length));
  }
  const center = points3
    .reduce((sum, point) => sum.add(point), new Vector3())
    .divideScalar(points3.length);
  const normal = new Vector3();
  for (let index = 0; index < points3.length; index += 1) {
    const a = points3[index].clone().sub(center);
    const b = points3[(index + 1) % points3.length].clone().sub(center);
    normal.add(new Vector3().crossVectors(a, b));
  }
  if (normal.lengthSq() === 0) return save(unavailable("degenerate_boundary", loops.length));
  normal.normalize();

  let axisU: Vector3 | null = null;
  for (const point of points3) {
    const candidate = point.clone().sub(center);
    candidate.addScaledVector(normal, -candidate.dot(normal));
    if (candidate.lengthSq() > 0) {
      axisU = candidate.normalize();
      break;
    }
  }
  if (!axisU) return save(unavailable("degenerate_boundary", loops.length));
  const axisV = new Vector3().crossVectors(normal, axisU).normalize();
  const projected = points3.map((point) => {
    const relative = point.clone().sub(center);
    return new Vector2(relative.dot(axisU!), relative.dot(axisV));
  });
  if (isSelfIntersecting(projected)) {
    return save(unavailable("self_intersecting_boundary", loops.length));
  }

  const triangles = ShapeUtils.triangulateShape(projected, []);
  if (
    triangles.length !== loop.length - 2 ||
    triangles.some(
      (triangle) =>
        triangle.length !== 3 ||
        triangle.some((index) => !Number.isInteger(index) || index < 0 || index >= loop.length),
    )
  ) {
    return save(unavailable("triangulation_failed", loops.length));
  }

  const cap: ExperimentalDisplayCap = {
    positions: Float32Array.from(points3.flatMap((point) => [point.x, point.y, point.z])),
    index: Uint32Array.from(triangles.flat()),
    sourceVertexIndices: Uint32Array.from(loop),
    provenance: DataProvenance.Experimental,
  };
  return save({ state: "created", cap, boundaryLoopCount: 1 });
}

export async function inspectCrownTopology(
  crown: DisplayCapSource,
  isCancelled: () => boolean = () => false,
): Promise<CrownTopology | null> {
  if (crown.index.length !== crown.faceCount * 3 || crown.faceCount < 1 || crown.vertexCount < 3) {
    throw new Error(`crown_topology_input_invalid:${crown.toothRef}`);
  }

  const parent = new Uint32Array(crown.faceCount);
  const rank = new Uint8Array(crown.faceCount);
  const root = (input: number): number => {
    let node = input;
    while (parent[node] !== node) {
      parent[node] = parent[parent[node]];
      node = parent[node];
    }
    return node;
  };
  const join = (left: number, right: number) => {
    let a = root(left);
    let b = root(right);
    if (a === b) return;
    if (rank[a] < rank[b]) [a, b] = [b, a];
    parent[b] = a;
    if (rank[a] === rank[b]) rank[a] += 1;
  };

  const edges = new Map<string, EdgeUse>();
  const edgeAt = (a: number, b: number) => (a < b ? `${a}:${b}` : `${b}:${a}`);
  for (let face = 0; face < crown.faceCount; face += 1) {
    parent[face] = face;
    const offset = face * 3;
    const a = crown.index[offset];
    const b = crown.index[offset + 1];
    const c = crown.index[offset + 2];
    if (a >= crown.vertexCount || b >= crown.vertexCount || c >= crown.vertexCount) {
      throw new Error(`crown_topology_input_invalid:${crown.toothRef}`);
    }
    for (const [from, to] of [
      [a, b],
      [b, c],
      [c, a],
    ] as const) {
      const key = edgeAt(from, to);
      const previous = edges.get(key);
      if (previous) {
        previous.count += 1;
        join(face, previous.firstFace);
      } else {
        edges.set(key, { firstFace: face, count: 1 });
      }
    }
    if ((face + 1) % 8192 === 0) {
      await yieldToBrowser();
      if (isCancelled()) return null;
    }
  }

  if (isCancelled()) return null;
  let boundaryEdges = 0;
  let nonManifoldEdges = 0;
  let processedEdges = 0;
  for (const use of edges.values()) {
    if (use.count === 1) boundaryEdges += 1;
    else if (use.count > 2) nonManifoldEdges += 1;
    processedEdges += 1;
    if (processedEdges % 8192 === 0) {
      await yieldToBrowser();
      if (isCancelled()) return null;
    }
  }
  const components = new Set<number>();
  for (let face = 0; face < crown.faceCount; face += 1) {
    components.add(root(face));
    if ((face + 1) % 8192 === 0) {
      await yieldToBrowser();
      if (isCancelled()) return null;
    }
  }

  const cap = experimentalDisplayCapFor(crown);
  const displayCapStatus =
    cap.state === "unavailable"
      ? {
          state: "unavailable" as const,
          boundaryLoopCount: cap.boundaryLoopCount,
          reason: cap.reason,
        }
      : cap.state === "created"
        ? { state: "created" as const, boundaryLoopCount: cap.boundaryLoopCount }
        : { state: "not_required" as const, boundaryLoopCount: cap.boundaryLoopCount };
  return {
    faceCount: crown.faceCount,
    boundaryEdges,
    nonManifoldEdges,
    connectedComponents: components.size,
    state: boundaryEdges === 0 && nonManifoldEdges === 0 ? "INDEX_CLOSED" : "OPEN_OR_NONMANIFOLD",
    displayCap: displayCapStatus,
  };
}
