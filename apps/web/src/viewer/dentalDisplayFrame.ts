/**
 * PRESENTATION_ONLY dental display frame.
 * Derives reversible yaw and frontal roll so the arch faces forward and level.
 * Never mutates source vertex arrays / scan bytes.
 */

export interface DentalDisplayFrame {
  /** Radians about +Y applied to the presentation scene group. */
  yawRadians: number;
  /** Presentation-only X tilt for scans whose occlusal plane lies in XY. */
  pitchRadians?: number;
  /** Presentation-only roll about +Z to level the arch in a frontal view. */
  rollRadians: number;
  /** Degrees for diagnostics / Technical Mode. */
  yawDegrees: number;
  rollDegrees: number;
  /** True when a non-trivial correction was computed. */
  applied: boolean;
  kind: "PRESENTATION_ONLY";
  clinicalOrientation: false;
}

const EMPTY: DentalDisplayFrame = {
  yawRadians: 0,
  yawDegrees: 0,
  rollRadians: 0,
  rollDegrees: 0,
  applied: false,
  kind: "PRESENTATION_ONLY",
  clinicalOrientation: false,
};

function pushVertex(
  xs: number[],
  zs: number[],
  x: number,
  z: number,
): void {
  if (!Number.isFinite(x) || !Number.isFinite(z)) return;
  xs.push(x);
  zs.push(z);
}

/** Collect XZ samples from packed xyz float array or vertex tuples. */
export function sampleArchXZ(
  vertices: ArrayLike<number> | ReadonlyArray<ReadonlyArray<number> | [number, number, number]>,
  strideHint?: "packed" | "tuples",
): { xs: number[]; zs: number[] } {
  const xs: number[] = [];
  const zs: number[] = [];
  if (!vertices || (vertices as ArrayLike<number>).length === 0) return { xs, zs };

  const asArray = vertices as ArrayLike<number>;
  const first = (vertices as ReadonlyArray<unknown>)[0];
  const isTuples =
    strideHint === "tuples" ||
    (strideHint !== "packed" && Array.isArray(first));

  if (isTuples) {
    const tuples = vertices as ReadonlyArray<ReadonlyArray<number>>;
    const step = Math.max(1, Math.floor(tuples.length / 8000));
    for (let i = 0; i < tuples.length; i += step) {
      const v = tuples[i];
      if (!v || v.length < 3) continue;
      pushVertex(xs, zs, Number(v[0]), Number(v[2]));
    }
    return { xs, zs };
  }

  const packed = asArray;
  const step = Math.max(3, Math.floor(packed.length / 24000) * 3);
  for (let i = 0; i + 2 < packed.length; i += step) {
    pushVertex(xs, zs, Number(packed[i]), Number(packed[i + 2]));
  }
  return { xs, zs };
}

/**
 * Compute yaw that aligns arch anterior with +Z and lateral with ±X.
 * Uses 2D PCA on the XZ projection — presentation heuristic only.
 */
export function computeDentalDisplayYawFromXZ(
  xs: readonly number[],
  zs: readonly number[],
): DentalDisplayFrame {
  const n = Math.min(xs.length, zs.length);
  if (n < 32) return EMPTY;

  let meanX = 0;
  let meanZ = 0;
  for (let i = 0; i < n; i += 1) {
    meanX += xs[i]!;
    meanZ += zs[i]!;
  }
  meanX /= n;
  meanZ /= n;

  let cxx = 0;
  let czz = 0;
  let cxz = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i]! - meanX;
    const dz = zs[i]! - meanZ;
    cxx += dx * dx;
    czz += dz * dz;
    cxz += dx * dz;
  }
  cxx /= n;
  czz /= n;
  cxz /= n;

  // Eigenvector for largest eigenvalue (lateral for a dental arch).
  const trace = cxx + czz;
  const det = cxx * czz - cxz * cxz;
  const disc = Math.max(0, (trace * trace) / 4 - det);
  const lambda1 = trace / 2 + Math.sqrt(disc);
  let latX = cxz;
  let latZ = lambda1 - cxx;
  if (Math.abs(latX) + Math.abs(latZ) < 1e-12) {
    latX = 1;
    latZ = 0;
  }
  const latLen = Math.hypot(latX, latZ) || 1;
  latX /= latLen;
  latZ /= latLen;

  // AP is perpendicular in XZ.
  let apX = -latZ;
  let apZ = latX;

  // Anterior = side with greater extent along AP (horseshoe opens forward).
  let minAp = Infinity;
  let maxAp = -Infinity;
  for (let i = 0; i < n; i += 1) {
    const ap = (xs[i]! - meanX) * apX + (zs[i]! - meanZ) * apZ;
    if (ap < minAp) minAp = ap;
    if (ap > maxAp) maxAp = ap;
  }
  if (Math.abs(maxAp) < Math.abs(minAp)) {
    apX = -apX;
    apZ = -apZ;
  }

  // Three.js object.rotation.y = θ applies RotY(θ) to vertices.
  // To map AP → +Z we need θ = -atan2(apX, apZ) (positive atan2 doubles the error).
  // Prefer the smaller yaw (avoid 180° flips that look "backwards").
  let yawRadians = -Math.atan2(apX, apZ);
  if (yawRadians > Math.PI / 2) yawRadians -= Math.PI;
  else if (yawRadians < -Math.PI / 2) yawRadians += Math.PI;
  const yawDegrees = (yawRadians * 180) / Math.PI;
  if (!Number.isFinite(yawRadians) || Math.abs(yawDegrees) < 0.75) {
    return EMPTY;
  }
  // Guard against pathological flips — after half-turn unwrap, arches stay within ~55°.
  if (Math.abs(yawDegrees) > 55) {
    return EMPTY;
  }
  return {
    yawRadians,
    yawDegrees,
    rollRadians: 0,
    rollDegrees: 0,
    applied: true,
    kind: "PRESENTATION_ONLY",
    clinicalOrientation: false,
  };
}

function addFrontalRoll(
  frame: DentalDisplayFrame,
  points: readonly [number, number, number][],
): DentalDisplayFrame {
  if (points.length < 32) return frame;

  const pitch = frame.pitchRadians ?? 0;
  const yaw = frame.yawRadians;
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const xs: number[] = [];
  const ys: number[] = [];
  for (const [x, y, z] of points) {
    const pitchedY = y * cosPitch - z * sinPitch;
    const pitchedZ = y * sinPitch + z * cosPitch;
    xs.push(x * cosYaw + pitchedZ * sinYaw);
    ys.push(pitchedY);
  }

  const n = points.length;
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i += 1) {
    meanX += xs[i]!;
    meanY += ys[i]!;
  }
  meanX /= n;
  meanY /= n;

  let cxx = 0;
  let cyy = 0;
  let cxy = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i]! - meanX;
    const dy = ys[i]! - meanY;
    cxx += dx * dx;
    cyy += dy * dy;
    cxy += dx * dy;
  }
  const rollRadians = -0.5 * Math.atan2(2 * cxy, cxx - cyy);
  const rollDegrees = (rollRadians * 180) / Math.PI;
  if (!Number.isFinite(rollRadians) || Math.abs(rollDegrees) < 0.75 || Math.abs(rollDegrees) > 55) {
    return frame;
  }
  return { ...frame, rollRadians, rollDegrees, applied: true };
}

export function computeDentalDisplayFrame(
  verticesList: ReadonlyArray<
    ArrayLike<number> | ReadonlyArray<ReadonlyArray<number> | [number, number, number]>
  >,
): DentalDisplayFrame {
  const points: [number, number, number][] = [];
  for (const vertices of verticesList) {
    if (Array.isArray((vertices as ReadonlyArray<unknown>)[0])) {
      for (const p of vertices as ReadonlyArray<ReadonlyArray<number>>) {
        if (p.length >= 3 && p.slice(0, 3).every(Number.isFinite)) points.push([p[0]!, p[1]!, p[2]!]);
      }
    } else {
      const packed = vertices as ArrayLike<number>;
      for (let i = 0; i + 2 < packed.length; i += 30) {
        const p: [number, number, number] = [Number(packed[i]), Number(packed[i + 1]), Number(packed[i + 2])];
        if (p.every(Number.isFinite)) points.push(p);
      }
    }
  }
  const xs: number[] = [];
  const zs: number[] = [];
  for (const vertices of verticesList) {
    const sample = sampleArchXZ(vertices);
    xs.push(...sample.xs);
    zs.push(...sample.zs);
  }
  return frameForPoints(points, xs, zs);
}

/**
 * Prefer tooth-labeled vertices for PCA so gingiva fringe / scan base
 * does not bias the presentation frame. Labels are presentation inputs only.
 */
export function computeDentalDisplayFrameFromLabeled(
  arches: ReadonlyArray<{
    vertices: ArrayLike<number> | ReadonlyArray<ReadonlyArray<number> | [number, number, number]>;
    vertexLabels?: readonly number[] | null;
  }>,
): DentalDisplayFrame {
  const xs: number[] = [];
  const zs: number[] = [];
  const points: [number, number, number][] = [];
  for (const arch of arches) {
    const labels = arch.vertexLabels;
    const first = (arch.vertices as ReadonlyArray<unknown>)[0];
    const isTuples = Array.isArray(first);
    if (isTuples && labels && labels.length > 0) {
      const tuples = arch.vertices as ReadonlyArray<ReadonlyArray<number>>;
      const step = Math.max(1, Math.floor(tuples.length / 8000));
      for (let i = 0; i < tuples.length; i += step) {
        if ((labels[i] ?? -1) < 0) continue;
        const v = tuples[i];
        if (!v || v.length < 3) continue;
        const point: [number, number, number] = [Number(v[0]), Number(v[1]), Number(v[2])];
        if (!point.every(Number.isFinite)) continue;
        points.push(point);
        pushVertex(xs, zs, point[0], point[2]);
      }
      continue;
    }
    if (Array.isArray(first)) {
      const tuples = arch.vertices as ReadonlyArray<ReadonlyArray<number>>;
      const step = Math.max(1, Math.floor(tuples.length / 8000));
      for (let i = 0; i < tuples.length; i += step) {
        const v = tuples[i];
        if (!v || v.length < 3) continue;
        const point: [number, number, number] = [Number(v[0]), Number(v[1]), Number(v[2])];
        if (!point.every(Number.isFinite)) continue;
        points.push(point);
        pushVertex(xs, zs, point[0], point[2]);
      }
    } else {
      const packed = arch.vertices as ArrayLike<number>;
      const step = Math.max(3, Math.floor(packed.length / 24000) * 3);
      for (let i = 0; i + 2 < packed.length; i += step) {
        const point: [number, number, number] = [
          Number(packed[i]),
          Number(packed[i + 1]),
          Number(packed[i + 2]),
        ];
        if (!point.every(Number.isFinite)) continue;
        points.push(point);
        pushVertex(xs, zs, point[0], point[2]);
      }
    }
  }
  if (xs.length < 32) {
    return computeDentalDisplayFrame(arches.map((arch) => arch.vertices));
  }
  // Tooth-labeled samples can sit in the XY plane (Z is only scan thickness).
  // The unlabeled path already pitches those scans so Front is buccal; this
  // path must do the same or Segmentation/Design leave the arch flat.
  return frameForPoints(points, xs, zs);
}

export interface BiteBasis {
  superior: [number, number, number];
  anterior: [number, number, number];
}

/**
 * Presentation basis for a bite already stored in scan coordinates.
 * Superior is the thin occlusal axis, signed so the upper arch is up.
 * Anterior is the open side of the horseshoe. Screen 3 maps these to +Y and +Z,
 * which is where the Front camera looks. Source vertices are not moved.
 */
export function biteBasisFromArchSamples(
  upper: ReadonlyArray<readonly [number, number, number]>,
  lower: ReadonlyArray<readonly [number, number, number]>,
  incisors: ReadonlyArray<readonly [number, number, number]> = [],
): BiteBasis | null {
  if (upper.length < 32 || lower.length < 32) return null;
  const points = [...upper, ...lower];
  const mean = [0, 0, 0];
  for (const point of points) for (let axis = 0; axis < 3; axis += 1) mean[axis]! += point[axis]! / points.length;
  const covariance = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (const point of points) {
    const delta = [point[0]! - mean[0]!, point[1]! - mean[1]!, point[2]! - mean[2]!];
    for (let row = 0; row < 3; row += 1) {
      for (let column = 0; column < 3; column += 1) covariance[row]![column]! += delta[row]! * delta[column]!;
    }
  }
  // Power iteration on the two large axes, then the thin axis is their cross product.
  const largest = principalAxis(covariance, [1, 0, 0]);
  const second = principalAxis(covariance, orthogonal([0, 1, 0], largest), largest);
  let superior = cross(largest, second);
  normalize(superior);
  const upperMean = centroid(upper);
  const lowerMean = centroid(lower);
  const opening = [upperMean[0] - lowerMean[0], upperMean[1] - lowerMean[1], upperMean[2] - lowerMean[2]];
  if (dot(opening, superior) < 0) superior = [-superior[0], -superior[1], -superior[2]];
  let anterior: [number, number, number] | null = null;
  if (incisors.length >= 8) {
    const incisor = centroid(incisors);
    anterior = [incisor[0] - mean[0]!, incisor[1] - mean[1]!, incisor[2] - mean[2]!];
  } else {
    anterior = openAnterior(points, mean, superior);
  }
  if (!anterior) return null;
  anterior = reject(anterior, superior);
  if (Math.hypot(...anterior) < 1e-6) return null;
  normalize(anterior);
  return { superior, anterior: anterior as [number, number, number] };
}

function centroid(points: ReadonlyArray<readonly [number, number, number]>): [number, number, number] {
  const mean: [number, number, number] = [0, 0, 0];
  for (const point of points) for (let axis = 0; axis < 3; axis += 1) mean[axis] += point[axis]! / points.length;
  return mean;
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
}

function normalize(vector: [number, number, number]): void {
  const length = Math.hypot(vector[0], vector[1], vector[2]) || 1;
  vector[0] /= length;
  vector[1] /= length;
  vector[2] /= length;
}

function orthogonal(vector: readonly number[], axis: readonly number[]): [number, number, number] {
  const removed = reject(vector, axis);
  if (Math.hypot(...removed) < 1e-6) return reject([0, 0, 1], axis) as [number, number, number];
  return removed as [number, number, number];
}

function reject(vector: readonly number[], axis: readonly number[]): [number, number, number] {
  const scale = dot(vector, axis);
  return [vector[0]! - axis[0]! * scale, vector[1]! - axis[1]! * scale, vector[2]! - axis[2]! * scale];
}

function principalAxis(
  covariance: readonly (readonly number[])[],
  seed: [number, number, number],
  remove?: readonly [number, number, number],
): [number, number, number] {
  const axis = remove ? orthogonal(seed, remove) : ([...seed] as [number, number, number]);
  normalize(axis);
  for (let iteration = 0; iteration < 24; iteration += 1) {
    const next: [number, number, number] = [0, 0, 0];
    for (let row = 0; row < 3; row += 1) next[row] = dot(covariance[row]!, axis);
    if (remove) {
      const flattened = reject(next, remove);
      next[0] = flattened[0];
      next[1] = flattened[1];
      next[2] = flattened[2];
    }
    normalize(next);
    axis[0] = next[0];
    axis[1] = next[1];
    axis[2] = next[2];
  }
  return axis;
}

function openAnterior(
  points: ReadonlyArray<readonly [number, number, number]>,
  mean: readonly number[],
  superior: readonly [number, number, number],
): [number, number, number] | null {
  const plane = points.map((point) => reject([point[0]! - mean[0]!, point[1]! - mean[1]!, point[2]! - mean[2]!], superior));
  let cxx = 0;
  let cyy = 0;
  let czz = 0;
  let cxy = 0;
  let cxz = 0;
  let cyz = 0;
  for (const point of plane) {
    cxx += point[0] * point[0];
    cyy += point[1] * point[1];
    czz += point[2] * point[2];
    cxy += point[0] * point[1];
    cxz += point[0] * point[2];
    cyz += point[1] * point[2];
  }
  const lateral = principalAxis(
    [
      [cxx, cxy, cxz],
      [cxy, cyy, cyz],
      [cxz, cyz, czz],
    ],
    [1, 0, 0],
  );
  let anterior = cross(superior, lateral);
  normalize(anterior);
  let min = Infinity;
  let max = -Infinity;
  for (const point of plane) {
    const projection = dot(point, anterior);
    if (projection < min) min = projection;
    if (projection > max) max = projection;
  }
  if (Math.abs(max) < Math.abs(min)) anterior = [-anterior[0], -anterior[1], -anterior[2]];
  return anterior;
}

function frameForPoints(
  points: readonly [number, number, number][],
  xs: readonly number[],
  zs: readonly number[],
): DentalDisplayFrame {
  if (points.length >= 32) {
    const mean = [0, 0, 0];
    for (const p of points) for (let i = 0; i < 3; i += 1) mean[i]! += p[i]! / points.length;
    const variance = [0, 0, 0];
    for (const p of points) for (let i = 0; i < 3; i += 1) variance[i]! += (p[i]! - mean[i]!) ** 2 / points.length;
    if (variance[2]! < variance[1]! * 0.55 && variance[2]! < variance[0]! * 0.55) {
      const yaw = computeDentalDisplayYawFromXZ(
        points.map((p) => p[0]),
        points.map((p) => -p[1]),
      );
      return addFrontalRoll({ ...yaw, pitchRadians: -Math.PI / 2, applied: true }, points);
    }
  }
  return addFrontalRoll({ ...computeDentalDisplayYawFromXZ(xs, zs), pitchRadians: 0 }, points);
}
