/**
 * Treatment-plan display of the model the doctor accepted in Verify.
 *
 * The pose still uses the clinical crown and its pivot. This module only builds the
 * meshes that are drawn: a closed tooth, and gingiva weights so the socket moves
 * with that tooth. It does not change a pose, a stage, or a stored mesh.
 */

export interface IndexedMesh {
  positions: Float32Array;
  index: Uint32Array;
}

export interface GingivaWeight {
  vertex: number;
  tooth: number;
  weight: number;
}

const POLISH_STEPS = 6;
const POLISH_LAMBDA = 0.45;
const GINGIVA_POLISH_STEPS = 8;
const GINGIVA_POLISH_LAMBDA = 0.5;
const CAP_OFFSET_MM = 0.45;
/** Only the gingiva that sits on the crown itself. A wider cut leaves a dark seam. */
const TOOTH_CARVE_MM = 0.18;
/** Closed tooth overlaps the gingiva just enough to hide the seam. */
const TUCK_MM = 0.35;
const RIM_MM = 1.4;
const COLLAR_MM = 3.2;

export function solidTooth(mesh: IndexedMesh): IndexedMesh {
  const polished = polishInterior(mesh.positions, mesh.index);
  return tuckOutward(capOpenings({ positions: polished, index: mesh.index }), TUCK_MM);
}

export function gingivaAroundTeeth(
  gingiva: IndexedMesh,
  teeth: readonly IndexedMesh[],
): { mesh: IndexedMesh; weights: GingivaWeight[] } {
  const welded = gingiva.index.length > 0 ? gingiva : weldSoup(gingiva.positions);
  const hash = toothHash(teeth);
  const keep: number[] = [];
  const index = welded.index;
  for (let face = 0; face < index.length; face += 3) {
    const a = index[face];
    const b = index[face + 1];
    const c = index[face + 2];
    const ax = welded.positions[a * 3];
    const ay = welded.positions[a * 3 + 1];
    const az = welded.positions[a * 3 + 2];
    const cx = (ax + welded.positions[b * 3] + welded.positions[c * 3]) / 3;
    const cy = (ay + welded.positions[b * 3 + 1] + welded.positions[c * 3 + 1]) / 3;
    const cz = (az + welded.positions[b * 3 + 2] + welded.positions[c * 3 + 2]) / 3;
    if (nearestTooth(hash, cx, cy, cz) > TOOTH_CARVE_MM) keep.push(a, b, c);
  }
  const mesh = compact({ positions: welded.positions, index: new Uint32Array(keep) });
  const smoothed = {
    positions: polishInterior(mesh.positions, mesh.index, GINGIVA_POLISH_STEPS, GINGIVA_POLISH_LAMBDA),
    index: mesh.index,
  };
  return { mesh: smoothed, weights: collarWeights(smoothed, hash) };
}

/** `out` is the posed gingiva. `rest` and `teeth` are column-major 4x4 matrices, tooth 0..n-1. */
export function poseGingiva(
  rest: Float32Array,
  weights: readonly GingivaWeight[],
  teeth: readonly Float32Array[],
  out: Float32Array,
): void {
  out.set(rest);
  for (const item of weights) {
    const matrix = teeth[item.tooth];
    if (!matrix) continue;
    const at = item.vertex * 3;
    const x = rest[at];
    const y = rest[at + 1];
    const z = rest[at + 2];
    const px = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12];
    const py = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13];
    const pz = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14];
    const w = item.weight;
    out[at] = x + (px - x) * w;
    out[at + 1] = y + (py - y) * w;
    out[at + 2] = z + (pz - z) * w;
  }
}

function polishInterior(
  positions: Float32Array,
  index: Uint32Array,
  steps = POLISH_STEPS,
  lambda = POLISH_LAMBDA,
): Float32Array {
  const count = positions.length / 3;
  const neighbors: number[][] = Array.from({ length: count }, () => []);
  const seen = new Set<string>();
  const link = (a: number, b: number) => {
    const key = a < b ? `${a}:${b}` : `${b}:${a}`;
    if (seen.has(key)) return;
    seen.add(key);
    neighbors[a].push(b);
    neighbors[b].push(a);
  };
  const uses = new Map<string, number>();
  for (let face = 0; face < index.length; face += 3) {
    const tri = [index[face], index[face + 1], index[face + 2]];
    for (let edge = 0; edge < 3; edge += 1) {
      const a = tri[edge];
      const b = tri[(edge + 1) % 3];
      link(a, b);
      const key = a < b ? `${a}:${b}` : `${b}:${a}`;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  const locked = new Uint8Array(count);
  for (const [key, n] of uses) {
    if (n !== 1) continue;
    const [a, b] = key.split(":").map(Number);
    locked[a] = 1;
    locked[b] = 1;
  }
  let current = Float32Array.from(positions);
  const next = new Float32Array(current.length);
  for (let step = 0; step < steps; step += 1) {
    next.set(current);
    for (let vertex = 0; vertex < count; vertex += 1) {
      const ring = neighbors[vertex];
      if (locked[vertex] || ring.length === 0) continue;
      let x = 0;
      let y = 0;
      let z = 0;
      for (const other of ring) {
        x += current[other * 3];
        y += current[other * 3 + 1];
        z += current[other * 3 + 2];
      }
      const at = vertex * 3;
      next[at] = current[at] + ((x / ring.length - current[at]) * lambda);
      next[at + 1] = current[at + 1] + ((y / ring.length - current[at + 1]) * lambda);
      next[at + 2] = current[at + 2] + ((z / ring.length - current[at + 2]) * lambda);
    }
    current = next.slice();
  }
  return current;
}

function capOpenings(mesh: IndexedMesh): IndexedMesh {
  const outgoing = new Map<number, number[]>();
  const uses = new Map<string, number>();
  const undirected = (a: number, b: number) => (a < b ? `${a}:${b}` : `${b}:${a}`);
  const index = mesh.index;
  for (let face = 0; face < index.length; face += 3) {
    const tri = [index[face], index[face + 1], index[face + 2]];
    for (let edge = 0; edge < 3; edge += 1) {
      const a = tri[edge];
      const b = tri[(edge + 1) % 3];
      const key = undirected(a, b);
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  for (let face = 0; face < index.length; face += 3) {
    const tri = [index[face], index[face + 1], index[face + 2]];
    for (let edge = 0; edge < 3; edge += 1) {
      const a = tri[edge];
      const b = tri[(edge + 1) % 3];
      if (uses.get(undirected(a, b)) !== 1) continue;
      const list = outgoing.get(a) ?? [];
      list.push(b);
      outgoing.set(a, list);
    }
  }
  const used = new Set<string>();
  const loops: number[][] = [];
  for (const [start, nexts] of outgoing) {
    for (const first of nexts) {
      const seed = `${start}:${first}`;
      if (used.has(seed)) continue;
      const loop = [start];
      used.add(seed);
      let prev = start;
      let cursor = first;
      let closed = false;
      while (loop.length <= outgoing.size + 1) {
        if (cursor === start) {
          closed = true;
          break;
        }
        loop.push(cursor);
        const options = outgoing.get(cursor) ?? [];
        const nxt = options.find((item) => !used.has(`${cursor}:${item}`));
        if (nxt === undefined) break;
        used.add(`${cursor}:${nxt}`);
        prev = cursor;
        cursor = nxt;
      }
      if (closed && loop.length >= 3) loops.push(loop);
      else void prev;
    }
  }
  if (loops.length === 0) return mesh;
  const positions = Array.from(mesh.positions);
  const faces = Array.from(mesh.index);
  let cx = 0;
  let cy = 0;
  let cz = 0;
  const count = mesh.positions.length / 3;
  for (let vertex = 0; vertex < count; vertex += 1) {
    cx += mesh.positions[vertex * 3];
    cy += mesh.positions[vertex * 3 + 1];
    cz += mesh.positions[vertex * 3 + 2];
  }
  cx /= count;
  cy /= count;
  cz /= count;
  for (const loop of loops) {
    let bx = 0;
    let by = 0;
    let bz = 0;
    for (const vertex of loop) {
      bx += mesh.positions[vertex * 3];
      by += mesh.positions[vertex * 3 + 1];
      bz += mesh.positions[vertex * 3 + 2];
    }
    bx /= loop.length;
    by /= loop.length;
    bz /= loop.length;
    let dx = bx - cx;
    let dy = by - cy;
    let dz = bz - cz;
    const length = Math.hypot(dx, dy, dz) || 1;
    dx /= length;
    dy /= length;
    dz /= length;
    const cap = positions.length / 3;
    positions.push(bx + dx * CAP_OFFSET_MM, by + dy * CAP_OFFSET_MM, bz + dz * CAP_OFFSET_MM);
    for (let item = 0; item < loop.length; item += 1) {
      const a = loop[item];
      const b = loop[(item + 1) % loop.length];
      const ax = mesh.positions[a * 3];
      const ay = mesh.positions[a * 3 + 1];
      const az = mesh.positions[a * 3 + 2];
      const ex = mesh.positions[b * 3] - ax;
      const ey = mesh.positions[b * 3 + 1] - ay;
      const ez = mesh.positions[b * 3 + 2] - az;
      const fx = positions[cap * 3] - ax;
      const fy = positions[cap * 3 + 1] - ay;
      const fz = positions[cap * 3 + 2] - az;
      const outward = (ey * fz - ez * fy) * dx + (ez * fx - ex * fz) * dy + (ex * fy - ey * fx) * dz;
      if (outward >= 0) faces.push(a, b, cap);
      else faces.push(a, cap, b);
    }
  }
  return { positions: Float32Array.from(positions), index: Uint32Array.from(faces) };
}

function tuckOutward(mesh: IndexedMesh, distance: number): IndexedMesh {
  const count = mesh.positions.length / 3;
  const normal = new Float32Array(mesh.positions.length);
  const source = mesh.positions;
  const index = mesh.index;
  for (let face = 0; face < index.length; face += 3) {
    const a = index[face] * 3;
    const b = index[face + 1] * 3;
    const c = index[face + 2] * 3;
    const ux = source[b] - source[a];
    const uy = source[b + 1] - source[a + 1];
    const uz = source[b + 2] - source[a + 2];
    const vx = source[c] - source[a];
    const vy = source[c + 1] - source[a + 1];
    const vz = source[c + 2] - source[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    normal[a] += nx;
    normal[a + 1] += ny;
    normal[a + 2] += nz;
    normal[b] += nx;
    normal[b + 1] += ny;
    normal[b + 2] += nz;
    normal[c] += nx;
    normal[c + 1] += ny;
    normal[c + 2] += nz;
  }
  const positions = new Float32Array(source);
  for (let vertex = 0; vertex < count; vertex += 1) {
    const at = vertex * 3;
    const length = Math.hypot(normal[at], normal[at + 1], normal[at + 2]) || 1;
    positions[at] += (normal[at] / length) * distance;
    positions[at + 1] += (normal[at + 1] / length) * distance;
    positions[at + 2] += (normal[at + 2] / length) * distance;
  }
  return { positions, index };
}

function weldSoup(soup: Float32Array): IndexedMesh {
  const map = new Map<string, number>();
  const positions: number[] = [];
  const index: number[] = [];
  for (let vertex = 0; vertex < soup.length / 3; vertex += 1) {
    const x = soup[vertex * 3];
    const y = soup[vertex * 3 + 1];
    const z = soup[vertex * 3 + 2];
    const key = `${Math.round(x * 1000)}:${Math.round(y * 1000)}:${Math.round(z * 1000)}`;
    let id = map.get(key);
    if (id === undefined) {
      id = positions.length / 3;
      map.set(key, id);
      positions.push(x, y, z);
    }
    index.push(id);
  }
  return { positions: Float32Array.from(positions), index: Uint32Array.from(index) };
}

interface Hash {
  cell: number;
  buckets: Map<string, number[]>;
  teeth: readonly IndexedMesh[];
}

function toothHash(teeth: readonly IndexedMesh[]): Hash {
  const cell = 0.8;
  const buckets = new Map<string, number[]>();
  teeth.forEach((tooth, toothIndex) => {
    const pos = tooth.positions;
    for (let vertex = 0; vertex < pos.length / 3; vertex += 1) {
      const key = cellKey(pos[vertex * 3], pos[vertex * 3 + 1], pos[vertex * 3 + 2], cell);
      const list = buckets.get(key) ?? [];
      list.push(toothIndex, vertex);
      buckets.set(key, list);
    }
  });
  return { cell, buckets, teeth };
}

function cellKey(x: number, y: number, z: number, cell: number): string {
  return `${Math.floor(x / cell)}:${Math.floor(y / cell)}:${Math.floor(z / cell)}`;
}

function nearestTooth(hash: Hash, x: number, y: number, z: number): number {
  const ix = Math.floor(x / hash.cell);
  const iy = Math.floor(y / hash.cell);
  const iz = Math.floor(z / hash.cell);
  let best = Infinity;
  for (let dx = -1; dx <= 1; dx += 1) {
    for (let dy = -1; dy <= 1; dy += 1) {
      for (let dz = -1; dz <= 1; dz += 1) {
        const list = hash.buckets.get(`${ix + dx}:${iy + dy}:${iz + dz}`);
        if (!list) continue;
        for (let item = 0; item < list.length; item += 2) {
          const pos = hash.teeth[list[item]].positions;
          const vertex = list[item + 1] * 3;
          const dist = Math.hypot(pos[vertex] - x, pos[vertex + 1] - y, pos[vertex + 2] - z);
          if (dist < best) best = dist;
        }
      }
    }
  }
  return best;
}

function collarWeights(mesh: IndexedMesh, hash: Hash): GingivaWeight[] {
  const weights: GingivaWeight[] = [];
  const count = mesh.positions.length / 3;
  const owner = new Int16Array(count).fill(-1);
  const amount = new Float32Array(count);
  for (let vertex = 0; vertex < count; vertex += 1) {
    const x = mesh.positions[vertex * 3];
    const y = mesh.positions[vertex * 3 + 1];
    const z = mesh.positions[vertex * 3 + 2];
    const dist = nearestTooth(hash, x, y, z);
    if (dist > COLLAR_MM) continue;
    let tooth = 0;
    let best = Infinity;
    hash.teeth.forEach((item, index) => {
      const sample = item.positions;
      const d = Math.hypot(sample[0] - x, sample[1] - y, sample[2] - z);
      if (d < best) {
        best = d;
        tooth = index;
      }
    });
    // The hash search above found the distance; recover the tooth from that same neighborhood.
    tooth = toothOf(hash, x, y, z);
    owner[vertex] = tooth;
    amount[vertex] = dist <= RIM_MM ? 1 : 1 - (dist - RIM_MM) / (COLLAR_MM - RIM_MM);
  }
  for (let vertex = 0; vertex < count; vertex += 1) {
    if (owner[vertex] < 0) continue;
    weights.push({ vertex, tooth: owner[vertex], weight: amount[vertex] });
  }
  return weights;
}

function toothOf(hash: Hash, x: number, y: number, z: number): number {
  const ix = Math.floor(x / hash.cell);
  const iy = Math.floor(y / hash.cell);
  const iz = Math.floor(z / hash.cell);
  let best = Infinity;
  let tooth = 0;
  for (let dx = -1; dx <= 1; dx += 1) {
    for (let dy = -1; dy <= 1; dy += 1) {
      for (let dz = -1; dz <= 1; dz += 1) {
        const list = hash.buckets.get(`${ix + dx}:${iy + dy}:${iz + dz}`);
        if (!list) continue;
        for (let item = 0; item < list.length; item += 2) {
          const pos = hash.teeth[list[item]].positions;
          const vertex = list[item + 1] * 3;
          const dist = Math.hypot(pos[vertex] - x, pos[vertex + 1] - y, pos[vertex + 2] - z);
          if (dist < best) {
            best = dist;
            tooth = list[item];
          }
        }
      }
    }
  }
  return tooth;
}

function compact(mesh: IndexedMesh): IndexedMesh {
  const map = new Int32Array(mesh.positions.length / 3).fill(-1);
  const positions: number[] = [];
  const index: number[] = [];
  for (const vertex of mesh.index) {
    let id = map[vertex];
    if (id < 0) {
      id = positions.length / 3;
      map[vertex] = id;
      positions.push(
        mesh.positions[vertex * 3],
        mesh.positions[vertex * 3 + 1],
        mesh.positions[vertex * 3 + 2],
      );
    }
    index.push(id);
  }
  return { positions: Float32Array.from(positions), index: Uint32Array.from(index) };
}
