/**
 * Rigid tooth-pose math for Screen 3; port of `domain/tooth_pose/rigid_pose.py`.
 *
 * Convention (tooth-pose/1): Hamilton quaternions, scalar first `[w, x, y, z]`,
 * active rotation of points, right-handed space, millimetres. A pose
 * `(pivot c, rotation q, translation t)` maps a Stage-0 point `p` to
 * `p' = R(q)(p - c) + c + t`. Agreement with the Python module is checked against
 * `tests/fixtures/screen3/rigid_pose_golden.json` to 1e-12.
 */

export type Quat = readonly [number, number, number, number];
export type Vec3 = readonly [number, number, number];
export type Mat3 = readonly [Vec3, Vec3, Vec3];
export type Mat4 = readonly [
  readonly [number, number, number, number],
  readonly [number, number, number, number],
  readonly [number, number, number, number],
  readonly [number, number, number, number],
];
export type RigidPose = readonly [pivot: Vec3, rotation: Quat, translation: Vec3];

export const QUATERNION_UNIT_TOLERANCE = 1e-6;
export const HEMISPHERE_EPSILON = 1e-12;
export const NLERP_DOT_THRESHOLD = 0.9995;
export const ROTATION_MATRIX_TOLERANCE = 1e-6;

export class RigidPoseError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.name = "RigidPoseError";
    this.code = code;
  }
}

function finiteArray(value: unknown, size: number, label: string): number[] {
  if (!Array.isArray(value) && !ArrayBuffer.isView(value)) {
    throw new RigidPoseError(`${label}_not_finite`);
  }
  const items = Array.from(value as ArrayLike<unknown>);
  if (items.length !== size) throw new RigidPoseError(`${label}_shape`);
  if (!items.every((item) => typeof item === "number" && Number.isFinite(item))) {
    throw new RigidPoseError(`${label}_not_finite`);
  }
  return items as number[];
}

function unitComponents(q: unknown): [number, number, number, number] {
  const [w, x, y, z] = finiteArray(q, 4, "quaternion");
  const length = Math.sqrt(w * w + x * x + y * y + z * z);
  if (length === 0 || Math.abs(length - 1) > QUATERNION_UNIT_TOLERANCE) {
    throw new RigidPoseError("quaternion_not_unit");
  }
  return [w, x, y, z];
}

function vec3(value: unknown, label: string): [number, number, number] {
  const [x, y, z] = finiteArray(value, 3, label);
  return [x, y, z];
}

function rotationMatrix(value: unknown, code: string): Mat3 {
  if (!Array.isArray(value) || value.length !== 3) throw new RigidPoseError(code);
  let rows: Vec3[];
  try {
    rows = value.map((row) => vec3(row, "matrix"));
  } catch {
    throw new RigidPoseError(code);
  }
  let worst = 0;
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      const dot = rows[0][i] * rows[0][j] + rows[1][i] * rows[1][j] + rows[2][i] * rows[2][j];
      worst = Math.max(worst, Math.abs(dot - (i === j ? 1 : 0)));
    }
  }
  if (worst > ROTATION_MATRIX_TOLERANCE || determinant(rows) <= 0) throw new RigidPoseError(code);
  return [rows[0], rows[1], rows[2]];
}

function determinant(m: readonly Vec3[]): number {
  return (
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  );
}

function matmul(a: Mat3, b: Mat3): Mat3 {
  const row = (i: number): Vec3 => [
    a[i][0] * b[0][0] + a[i][1] * b[1][0] + a[i][2] * b[2][0],
    a[i][0] * b[0][1] + a[i][1] * b[1][1] + a[i][2] * b[2][1],
    a[i][0] * b[0][2] + a[i][1] * b[1][2] + a[i][2] * b[2][2],
  ];
  return [row(0), row(1), row(2)];
}

function transpose(m: Mat3): Mat3 {
  return [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
  ];
}

const positiveZero = (value: number): number => value + 0;

/**
 * Normalise and choose the canonical hemisphere; `q` and `-q` map to one value.
 * Inside the `|w| <= 1e-12` band the sign is fixed by the first non-zero of
 * `(x, y, z)`, so `w` may end up negative by at most 1e-12 (same rotation).
 */
export function canonicalQuaternion(q: Quat): Quat {
  let components = unitComponents(q);
  const length = Math.hypot(...components);
  components = components.map((item) => item / length) as [number, number, number, number];
  if (components[0] < 0) {
    components = components.map((item) => -item) as [number, number, number, number];
  }
  if (Math.abs(components[0]) <= HEMISPHERE_EPSILON) {
    const first = components.slice(1).find((item) => item !== 0);
    if (first !== undefined && first < 0) {
      components = components.map((item) => -item) as [number, number, number, number];
    }
  }
  const [w, x, y, z] = components.map(positiveZero);
  return [w, x, y, z];
}

export function quaternionToMatrix(q: Quat): Mat3 {
  const [w, x, y, z] = unitComponents(q);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

export type ShepperdBranch = "trace" | "x" | "y" | "z";

export function shepperd(m: Mat3): { branch: ShepperdBranch; raw: Quat } {
  const trace = m[0][0] + m[1][1] + m[2][2];
  if (trace > 0) {
    const scale = Math.sqrt(trace + 1) * 2;
    return {
      branch: "trace",
      raw: [
        0.25 * scale,
        (m[2][1] - m[1][2]) / scale,
        (m[0][2] - m[2][0]) / scale,
        (m[1][0] - m[0][1]) / scale,
      ],
    };
  }
  if (m[0][0] >= m[1][1] && m[0][0] >= m[2][2]) {
    const scale = Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2;
    return {
      branch: "x",
      raw: [
        (m[2][1] - m[1][2]) / scale,
        0.25 * scale,
        (m[0][1] + m[1][0]) / scale,
        (m[0][2] + m[2][0]) / scale,
      ],
    };
  }
  if (m[1][1] >= m[2][2]) {
    const scale = Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2;
    return {
      branch: "y",
      raw: [
        (m[0][2] - m[2][0]) / scale,
        (m[0][1] + m[1][0]) / scale,
        0.25 * scale,
        (m[1][2] + m[2][1]) / scale,
      ],
    };
  }
  const scale = Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2;
  return {
    branch: "z",
    raw: [
      (m[1][0] - m[0][1]) / scale,
      (m[0][2] + m[2][0]) / scale,
      (m[1][2] + m[2][1]) / scale,
      0.25 * scale,
    ],
  };
}

export function matrixToQuaternion(m: Mat3): Quat {
  return canonicalQuaternion(shepperd(rotationMatrix(m, "matrix_not_rotation")).raw);
}

/** Hamilton product `a ⊗ b` (apply `b` first, then `a`), canonical. */
export function quaternionMultiply(a: Quat, b: Quat): Quat {
  const [aw, ax, ay, az] = unitComponents(a);
  const [bw, bx, by, bz] = unitComponents(b);
  return canonicalQuaternion([
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ]);
}

export function quaternionAngleDeg(q: Quat): number {
  const w = canonicalQuaternion(q)[0];
  return (2 * Math.acos(Math.min(1, Math.abs(w))) * 180) / Math.PI;
}

/** `vertices` is a flat `[x0, y0, z0, x1, ...]` array; returns a new flat Float64Array. */
export function applyPose(
  vertices: ArrayLike<number>,
  pivot: Vec3,
  q: Quat,
  t: Vec3,
): Float64Array {
  if (vertices.length % 3 !== 0) throw new RigidPoseError("vertices_shape");
  const c = vec3(pivot, "pivot");
  const d = vec3(t, "translation");
  const r = quaternionToMatrix(q);
  const out = new Float64Array(vertices.length);
  for (let offset = 0; offset < vertices.length; offset += 3) {
    const px = vertices[offset];
    const py = vertices[offset + 1];
    const pz = vertices[offset + 2];
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
      throw new RigidPoseError("vertices_not_finite");
    }
    const dx = px - c[0];
    const dy = py - c[1];
    const dz = pz - c[2];
    for (let i = 0; i < 3; i += 1) {
      out[offset + i] = r[i][0] * dx + r[i][1] * dy + r[i][2] * dz + c[i] + d[i];
    }
  }
  return out;
}

/** Row-major 4×4 homogeneous matrix of the same equation as `applyPose`. */
export function poseMatrix(pivot: Vec3, q: Quat, t: Vec3): Mat4 {
  const c = vec3(pivot, "pivot");
  const d = vec3(t, "translation");
  const r = quaternionToMatrix(q);
  const row = (i: number) =>
    [
      r[i][0],
      r[i][1],
      r[i][2],
      c[i] + d[i] - (r[i][0] * c[0] + r[i][1] * c[1] + r[i][2] * c[2]),
    ] as const;
  return [row(0), row(1), row(2), [0, 0, 0, 1]];
}

/**
 * Apply an increment about the current pivot `c + tOld`:
 * `R_new = R_inc · R_old` and `t_new = t_old + t_inc`; the pivot `c` is unchanged.
 */
export function composeIncrement(qOld: Quat, tOld: Vec3, qInc: Quat, tInc: Vec3): [Quat, Vec3] {
  const rotation = quaternionMultiply(qInc, qOld);
  const old = vec3(tOld, "translation");
  const inc = vec3(tInc, "translation");
  return [rotation, [old[0] + inc[0], old[1] + inc[1], old[2] + inc[2]]];
}

/**
 * Express a tooth-frame increment in world axes. `frameWorld` is row-major and its
 * columns are the axes `(x, y, z)` of the current tooth frame `R_old · F`.
 */
export function frameIncrementToWorld(
  frameWorld: Mat3,
  qIncLocal: Quat,
  tIncLocal: Vec3,
): [Quat, Vec3] {
  const basis = rotationMatrix(frameWorld, "frame_not_rotation");
  const local = quaternionToMatrix(qIncLocal);
  const t = vec3(tIncLocal, "translation");
  const translation: Vec3 = [
    basis[0][0] * t[0] + basis[0][1] * t[1] + basis[0][2] * t[2],
    basis[1][0] * t[0] + basis[1][1] * t[1] + basis[1][2] * t[2],
    basis[2][0] * t[0] + basis[2][1] * t[1] + basis[2][2] * t[2],
  ];
  const world = matmul(matmul(basis, local), transpose(basis));
  return [matrixToQuaternion(world), translation];
}

function interpolationFactor(s: number): number {
  if (typeof s !== "number" || !Number.isFinite(s) || s < 0 || s > 1) {
    throw new RigidPoseError("interpolation_factor_out_of_range");
  }
  return s;
}

/**
 * Shortest-path SLERP with normalised-lerp above dot 0.9995.
 * The result is not re-canonicalised; callers that persist it canonicalise it.
 */
export function slerp(q0: Quat, q1: Quat, s: number): Quat {
  const factor = interpolationFactor(s);
  const left = unitComponents(q0);
  let right = unitComponents(q1);
  let dot = left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3];
  if (dot < 0) {
    right = right.map((item) => -item) as [number, number, number, number];
    dot = -dot;
  }
  if (dot > NLERP_DOT_THRESHOLD) {
    const blended = left.map((item, i) => item + factor * (right[i] - item));
    const length = Math.sqrt(blended.reduce((sum, item) => sum + item * item, 0));
    if (length === 0) throw new RigidPoseError("slerp_collapsed");
    const [w, x, y, z] = blended.map((item) => item / length);
    return [w, x, y, z];
  }
  dot = Math.min(1, dot);
  const theta = Math.acos(dot);
  const sine = Math.sin(theta);
  if (sine === 0) throw new RigidPoseError("slerp_collapsed");
  const weightStart = Math.sin((1 - factor) * theta) / sine;
  const weightEnd = Math.sin(factor * theta) / sine;
  return unitComponents(left.map((item, i) => weightStart * item + weightEnd * right[i]));
}

export function lerp(t0: Vec3, t1: Vec3, s: number): Vec3 {
  const factor = interpolationFactor(s);
  const left = vec3(t0, "translation");
  const right = vec3(t1, "translation");
  const blended = left.map((item, i) => (1 - factor) * item + factor * right[i]);
  if (!blended.every(Number.isFinite)) throw new RigidPoseError("translation_not_finite");
  return [blended[0], blended[1], blended[2]];
}

/** Compare two `(pivot, rotation, translation)` poses; `q` and `-q` are equal. */
export function poseEqual(a: RigidPose, b: RigidPose, tolMm = 1e-9, tolQuat = 1e-12): boolean {
  const lengths = [...vec3(a[0], "pivot"), ...vec3(a[2], "translation")].map((item, i) =>
    Math.abs(item - [...vec3(b[0], "pivot"), ...vec3(b[2], "translation")][i]),
  );
  const qa = canonicalQuaternion(a[1]);
  const qb = canonicalQuaternion(b[1]);
  const same = Math.max(...qa.map((item, i) => Math.abs(item - qb[i])));
  const opposite = Math.max(...qa.map((item, i) => Math.abs(item + qb[i])));
  return Math.max(...lengths) <= tolMm && Math.min(same, opposite) <= tolQuat;
}
