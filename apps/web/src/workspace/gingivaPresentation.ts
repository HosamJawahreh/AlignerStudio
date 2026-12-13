/**
 * Verify composition B — global gingiva presentation (MeshLib M7, PRESENTATION_ONLY).
 *
 * The backend returns new positions for the moved vertices of the R14.3 base, bound to the
 * exact base bytes Verify already holds (fingerprint of the served float32 triangle corners).
 * They are written into a copy of that STL with recomputed facet normals; the downloaded base
 * buffer is never modified. Any mismatch leaves the raw accepted base on screen.
 */

export type GingivaArch = "upper" | "lower";
export type GingivaBuffers = Partial<Record<GingivaArch, ArrayBuffer>>;

export interface GingivaPresentationPayload {
  schema: string;
  arch: GingivaArch;
  frame: string;
  geometry_class: string;
  presentation_only: boolean;
  clinical_geometry: boolean;
  source_immutable: boolean;
  base_immutable: boolean;
  binding: {
    base_fingerprint: string;
    fingerprint_method: string;
    welding: string;
    base_vertex_count: number;
    base_face_count: number;
    topology_sha256: string;
  };
  displacement: { limit_mm: number };
  gates_all_pass: boolean;
  moved_count: number;
  moved_indices_b64: string;
  positions_b64: string;
}

export interface GingivaPresentationApi {
  getGingivaPresentation(caseId: string, arch: GingivaArch): Promise<GingivaPresentationPayload | null>;
}

export const GINGIVA_SCHEMA = "gingiva_presentation/v1";
export const GINGIVA_GEOMETRY_CLASS = "PRESENTATION_ONLY_DERIVED_GEOMETRY";
export const GINGIVA_FINGERPRINT_METHOD = "sha256:float32_le_triangle_corners_in_served_face_order";
export const GINGIVA_WELDING = "first_occurrence_exact_float32_corner_positions";
export const GINGIVA_MAX_MOVE_MM = 0.25;

const STL_HEADER = 84;
const STL_RECORD = 50;

/** Only an explicitly presentation-only, source-frame, gate-passing payload may move the base. */
export function gingivaPayloadAccepted(payload: GingivaPresentationPayload | null | undefined): boolean {
  return Boolean(
    payload &&
      payload.schema === GINGIVA_SCHEMA &&
      payload.frame === "SOURCE_COORDINATES" &&
      payload.geometry_class === GINGIVA_GEOMETRY_CLASS &&
      payload.presentation_only === true &&
      payload.clinical_geometry === false &&
      payload.source_immutable === true &&
      payload.base_immutable === true &&
      payload.gates_all_pass === true &&
      payload.binding?.fingerprint_method === GINGIVA_FINGERPRINT_METHOD &&
      payload.binding?.welding === GINGIVA_WELDING,
  );
}

function binaryStlFaceCount(buffer: ArrayBuffer): number | null {
  if (buffer.byteLength < STL_HEADER) return null;
  const count = new DataView(buffer).getUint32(80, true);
  return count > 0 && STL_HEADER + count * STL_RECORD === buffer.byteLength ? count : null;
}

function decodeBase64(text: string): Uint8Array {
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let index = 0; index < raw.length; index += 1) bytes[index] = raw.charCodeAt(index);
  return bytes;
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/**
 * The base STL with M7 positions applied, or null when the payload does not bind to exactly
 * this base (fingerprint, face/vertex count, indices, finiteness, 0.25 mm displacement).
 */
export async function applyGingivaPresentation(
  base: ArrayBuffer,
  payload: GingivaPresentationPayload,
): Promise<ArrayBuffer | null> {
  if (!gingivaPayloadAccepted(payload)) return null;
  const faceCount = binaryStlFaceCount(base);
  if (faceCount === null || faceCount !== payload.binding.base_face_count) return null;

  const view = new DataView(base);
  const corners = new Uint8Array(faceCount * 36);
  const source = new Uint8Array(base);
  for (let face = 0; face < faceCount; face += 1) {
    const offset = STL_HEADER + face * STL_RECORD + 12;
    corners.set(source.subarray(offset, offset + 36), face * 36);
  }
  if ((await sha256Hex(corners.buffer)) !== payload.binding.base_fingerprint) return null;

  // Weld exactly like the server: vertex ids by first appearance of each float32 position.
  const cornerFloats = new Float32Array(faceCount * 9);
  for (let index = 0; index < faceCount * 9; index += 1) {
    const face = Math.floor(index / 9);
    cornerFloats[index] = view.getFloat32(STL_HEADER + face * STL_RECORD + 12 + (index % 9) * 4, true);
  }
  const ids = new Map<string, number>();
  const cornerVertex = new Uint32Array(faceCount * 3);
  const basePositions: number[] = [];
  for (let corner = 0; corner < faceCount * 3; corner += 1) {
    const x = cornerFloats[corner * 3]!;
    const y = cornerFloats[corner * 3 + 1]!;
    const z = cornerFloats[corner * 3 + 2]!;
    const key = `${x},${y},${z}`;
    let id = ids.get(key);
    if (id === undefined) {
      id = ids.size;
      ids.set(key, id);
      basePositions.push(x, y, z);
    }
    cornerVertex[corner] = id;
  }
  const vertexCount = ids.size;
  if (vertexCount !== payload.binding.base_vertex_count) return null;

  let indices: Uint32Array;
  let moved: Float32Array;
  try {
    const indexBytes = decodeBase64(payload.moved_indices_b64);
    const positionBytes = decodeBase64(payload.positions_b64);
    if (indexBytes.length % 4 !== 0 || positionBytes.length % 12 !== 0) return null;
    indices = new Uint32Array(indexBytes.buffer.slice(0));
    moved = new Float32Array(positionBytes.buffer.slice(0));
  } catch {
    return null;
  }
  const count = indices.length;
  if (count !== payload.moved_count || moved.length !== count * 3) return null;
  const limit = Math.min(payload.displacement?.limit_mm ?? GINGIVA_MAX_MOVE_MM, GINGIVA_MAX_MOVE_MM);
  const positions = Float32Array.from(basePositions);
  const touched = new Uint8Array(vertexCount);
  let previous = -1;
  for (let k = 0; k < count; k += 1) {
    const id = indices[k]!;
    if (id >= vertexCount || id <= previous) return null;
    previous = id;
    const nx = moved[k * 3]!;
    const ny = moved[k * 3 + 1]!;
    const nz = moved[k * 3 + 2]!;
    if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(nz)) return null;
    const dx = nx - positions[id * 3]!;
    const dy = ny - positions[id * 3 + 1]!;
    const dz = nz - positions[id * 3 + 2]!;
    if (Math.sqrt(dx * dx + dy * dy + dz * dz) > limit) return null;
    positions[id * 3] = nx;
    positions[id * 3 + 1] = ny;
    positions[id * 3 + 2] = nz;
    touched[id] = 1;
  }

  const out = base.slice(0);
  const target = new DataView(out);
  for (let face = 0; face < faceCount; face += 1) {
    const a = cornerVertex[face * 3]!;
    const b = cornerVertex[face * 3 + 1]!;
    const c = cornerVertex[face * 3 + 2]!;
    if (!touched[a] && !touched[b] && !touched[c]) continue;
    const record = STL_HEADER + face * STL_RECORD;
    const ux = positions[b * 3]! - positions[a * 3]!;
    const uy = positions[b * 3 + 1]! - positions[a * 3 + 1]!;
    const uz = positions[b * 3 + 2]! - positions[a * 3 + 2]!;
    const vx = positions[c * 3]! - positions[a * 3]!;
    const vy = positions[c * 3 + 1]! - positions[a * 3 + 1]!;
    const vz = positions[c * 3 + 2]! - positions[a * 3 + 2]!;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const length = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (length > 0) {
      nx /= length;
      ny /= length;
      nz /= length;
    }
    target.setFloat32(record, nx, true);
    target.setFloat32(record + 4, ny, true);
    target.setFloat32(record + 8, nz, true);
    [a, b, c].forEach((id, k) => {
      const at = record + 12 + k * 12;
      target.setFloat32(at, positions[id * 3]!, true);
      target.setFloat32(at + 4, positions[id * 3 + 1]!, true);
      target.setFloat32(at + 8, positions[id * 3 + 2]!, true);
    });
  }
  return out;
}

/** Per arch: the M7-presented base, or nothing (the raw accepted base stays on screen). */
export async function hydrateGingivaPresentation(input: {
  api: GingivaPresentationApi;
  caseId: string;
  bases: GingivaBuffers;
}): Promise<GingivaBuffers> {
  const loaded: GingivaBuffers = {};
  await Promise.all(
    (["upper", "lower"] as const).map(async (arch) => {
      const base = input.bases[arch];
      if (!base) return;
      try {
        const payload = await input.api.getGingivaPresentation(input.caseId, arch);
        if (!payload || payload.arch !== arch) return;
        const presented = await applyGingivaPresentation(base, payload);
        if (presented) loaded[arch] = presented;
      } catch {
        // Raw accepted base remains the honest fallback.
      }
    }),
  );
  return loaded;
}
