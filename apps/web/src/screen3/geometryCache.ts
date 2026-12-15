/**
 * Screen 3 crown geometry cache (content-addressed, immutable).
 *
 * The session's crowns arrive once as one binary blob described by the geometry manifest
 * (float32 LE vertices + uint32 LE faces per crown). Every segment must re-hash to its
 * `crown_binding_sha256`: sha256(b"aligner-crown/1\0" + utf8(tooth_ref) + b"\0" + segment).
 *
 * Cache entries are keyed by that hash only and hold content only: the segment bytes plus
 * the `tooth_ref` the hash covers and the counts. Session metadata (case, session, arch,
 * role, accepted FDI) lives in the per-session binding, never in an entry, so two
 * sessions with the same crown share one entry. Stage playback never touches this module.
 */

import type { GeometryManifest, ManifestCrown, Sha256, ToothRef } from "./types";

export const GEOMETRY_MANIFEST_SCHEMA = "screen3-geometry-manifest/1";
export const CROWN_SEGMENT_FORMAT = "screen3-crown-segment/1" as const;
export const CROWN_HASH_DOMAIN = "aligner-crown/1";
export const DEFAULT_MEMORY_LIMIT_BYTES = 64 * 1024 * 1024;
export const DEFAULT_PERSISTENT_LIMIT_BYTES = 256 * 1024 * 1024;

const SHA256 = /^[0-9a-f]{64}$/;
const BYTES_PER_VERTEX = 12;
const BYTES_PER_FACE = 12;

export class GeometryCacheError extends Error {
  readonly code: string;
  readonly detail: Record<string, unknown>;

  constructor(code: string, detail: Record<string, unknown> = {}) {
    super(code);
    this.name = "GeometryCacheError";
    this.code = code;
    this.detail = detail;
  }
}

/** Decoded, verified crown. Treat the arrays as read-only: they back GPU buffers. */
export interface CrownGeometry {
  readonly crownBindingSha256: Sha256;
  readonly toothRef: ToothRef;
  readonly vertexCount: number;
  readonly faceCount: number;
  readonly positions: Float32Array;
  readonly index: Uint32Array;
  readonly byteLength: number;
}

/** Persistent entry: content only (no session metadata). */
export interface StoredCrownSegment {
  crown_binding_sha256: Sha256;
  tooth_ref: ToothRef;
  vertex_count: number;
  face_count: number;
  segment: ArrayBuffer;
  byte_length: number;
  last_used_at: number;
  format: typeof CROWN_SEGMENT_FORMAT;
}

export const STORED_SEGMENT_KEYS: readonly (keyof StoredCrownSegment)[] = [
  "crown_binding_sha256",
  "tooth_ref",
  "vertex_count",
  "face_count",
  "segment",
  "byte_length",
  "last_used_at",
  "format",
];

export interface GeometryStore {
  get(hash: Sha256): Promise<StoredCrownSegment | null>;
  put(record: StoredCrownSegment): Promise<void>;
  delete(hash: Sha256): Promise<void>;
  list(): Promise<StoredCrownSegment[]>;
}

export interface GeometrySource {
  getGeometryManifest(): Promise<GeometryManifest>;
  getGeometryBlob(
    manifest: Pick<GeometryManifest, "blob_url" | "blob_sha256">,
  ): Promise<ArrayBuffer>;
}

export interface GeometryLoadStats {
  crowns: number;
  fromMemory: number;
  fromPersistent: number;
  fromNetwork: number;
  blobFetches: number;
  blobBytes: number;
}

/** Per-session binding `tooth_ref -> crown`; the only place session identity appears. */
export interface SessionGeometry {
  readonly sessionId: Sha256;
  readonly blobSha256: Sha256;
  readonly manifest: GeometryManifest;
  readonly crowns: ReadonlyMap<ToothRef, CrownGeometry>;
  readonly stats: GeometryLoadStats;
}

const encoder = new TextEncoder();

export async function sha256Hex(data: BufferSource): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** The server's canonical crown hash over a segment (`aligner-crown/1`). */
export async function crownBindingSha256(toothRef: ToothRef, segment: Uint8Array): Promise<string> {
  const prefix = encoder.encode(`${CROWN_HASH_DOMAIN}\0${toothRef}\0`);
  const input = new Uint8Array(prefix.length + segment.length);
  input.set(prefix, 0);
  input.set(segment, prefix.length);
  return sha256Hex(input);
}

function isNonNegativeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

/** Structural checks; refuses anything the decoder could misread. */
export function validateManifest(manifest: GeometryManifest): void {
  const fail = (reason: string, extra: Record<string, unknown> = {}) => {
    throw new GeometryCacheError("geometry_manifest_invalid", { reason, ...extra });
  };
  if (manifest.schema !== GEOMETRY_MANIFEST_SCHEMA) fail("schema");
  if (manifest.byte_order !== "little") fail("byte_order");
  if (manifest.vertex_dtype !== "float32" || manifest.face_dtype !== "uint32") fail("dtype");
  if (manifest.vertex_components !== 3 || manifest.face_components !== 3) fail("components");
  if (manifest.coordinate_space !== "S" || manifest.units !== "mm") fail("space");
  if (manifest.immutable !== true || manifest.stage_transport !== "pose_only") fail("transport");
  if (!SHA256.test(manifest.blob_sha256) || !SHA256.test(manifest.session_id ?? "")) fail("ids");
  if (
    !SHA256.test(manifest.screen2_final_case_manifest_sha256 ?? "") &&
    !SHA256.test(manifest.screen2_automatic_draft_sha256 ?? "")
  ) {
    fail("screen2_final_case_binding");
  }
  if (!Array.isArray(manifest.crowns) || manifest.crowns.length === 0) fail("crowns");
  const refs = new Set<string>();
  const hashes = new Set<string>();
  let offset = 0;
  for (const crown of manifest.crowns) {
    const at = { tooth_ref: crown.tooth_ref };
    if (typeof crown.tooth_ref !== "string" || !crown.tooth_ref) fail("tooth_ref", at);
    if (!SHA256.test(crown.crown_binding_sha256)) fail("crown_hash", at);
    if (refs.has(crown.tooth_ref) || hashes.has(crown.crown_binding_sha256)) fail("duplicate", at);
    refs.add(crown.tooth_ref);
    hashes.add(crown.crown_binding_sha256);
    const counts = [crown.vertex_count, crown.face_count, crown.byte_offset, crown.byte_length];
    if (!counts.every(isNonNegativeInteger) || crown.vertex_count < 3 || crown.face_count < 1) {
      fail("counts", at);
    }
    const vertexBytes = crown.vertex_count * BYTES_PER_VERTEX;
    const faceBytes = crown.face_count * BYTES_PER_FACE;
    if (
      crown.byte_offset !== offset ||
      crown.byte_length !== vertexBytes + faceBytes ||
      crown.vertices_byte_offset !== crown.byte_offset ||
      crown.vertices_byte_length !== vertexBytes ||
      crown.faces_byte_offset !== crown.byte_offset + vertexBytes ||
      crown.faces_byte_length !== faceBytes
    ) {
      fail("layout", at);
    }
    offset += crown.byte_length;
  }
  if (manifest.blob_byte_length !== offset) fail("blob_length");
}

const LITTLE_ENDIAN_HOST = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/**
 * Decode one segment into independent typed arrays (copies, so the blob can be freed).
 * Face indices are checked against the vertex count.
 */
export function decodeCrownSegment(
  toothRef: ToothRef,
  crownBindingSha256Value: Sha256,
  vertexCount: number,
  faceCount: number,
  segment: Uint8Array,
): CrownGeometry {
  const vertexBytes = vertexCount * BYTES_PER_VERTEX;
  const faceBytes = faceCount * BYTES_PER_FACE;
  if (segment.byteLength !== vertexBytes + faceBytes) {
    throw new GeometryCacheError("crown_segment_length", { tooth_ref: toothRef });
  }
  const positions = new Float32Array(vertexCount * 3);
  const index = new Uint32Array(faceCount * 3);
  if (LITTLE_ENDIAN_HOST) {
    new Uint8Array(positions.buffer).set(segment.subarray(0, vertexBytes));
    new Uint8Array(index.buffer).set(segment.subarray(vertexBytes));
  } else {
    const view = new DataView(segment.buffer, segment.byteOffset, segment.byteLength);
    for (let i = 0; i < positions.length; i += 1) positions[i] = view.getFloat32(i * 4, true);
    for (let i = 0; i < index.length; i += 1) index[i] = view.getUint32(vertexBytes + i * 4, true);
  }
  for (let i = 0; i < positions.length; i += 1) {
    if (!Number.isFinite(positions[i])) {
      throw new GeometryCacheError("crown_vertices_not_finite", { tooth_ref: toothRef });
    }
  }
  for (let i = 0; i < index.length; i += 1) {
    if (index[i] >= vertexCount)
      throw new GeometryCacheError("crown_face_index", { tooth_ref: toothRef });
  }
  return {
    crownBindingSha256: crownBindingSha256Value,
    toothRef,
    vertexCount,
    faceCount,
    positions,
    index,
    byteLength: segment.byteLength,
  };
}

async function verifiedSegment(crown: ManifestCrown, segment: Uint8Array): Promise<CrownGeometry> {
  const actual = await crownBindingSha256(crown.tooth_ref, segment);
  if (actual !== crown.crown_binding_sha256) {
    throw new GeometryCacheError("crown_hash_mismatch", {
      tooth_ref: crown.tooth_ref,
      expected: crown.crown_binding_sha256,
      actual,
    });
  }
  return decodeCrownSegment(
    crown.tooth_ref,
    crown.crown_binding_sha256,
    crown.vertex_count,
    crown.face_count,
    segment,
  );
}

export interface GeometryCacheOptions {
  persistent?: GeometryStore | null;
  memoryLimitBytes?: number;
  persistentLimitBytes?: number;
  now?: () => number;
}

/**
 * Two levels: decoded crowns in memory (LRU by bytes) and verified segments in a
 * persistent store (IndexedDB in the browser). Both are keyed by crown hash only.
 */
export class GeometryCache {
  private readonly memory = new Map<Sha256, CrownGeometry>();
  private memoryBytes = 0;
  private readonly inflight = new Map<Sha256, Promise<SessionGeometry>>();
  private readonly persistent: GeometryStore | null;
  private readonly memoryLimit: number;
  private readonly persistentLimit: number;
  private readonly now: () => number;

  constructor(options: GeometryCacheOptions = {}) {
    this.persistent = options.persistent ?? null;
    this.memoryLimit = options.memoryLimitBytes ?? DEFAULT_MEMORY_LIMIT_BYTES;
    this.persistentLimit = options.persistentLimitBytes ?? DEFAULT_PERSISTENT_LIMIT_BYTES;
    this.now = options.now ?? (() => Date.now());
  }

  /** Decoded crown by hash, if resident in memory. */
  peek(hash: Sha256): CrownGeometry | null {
    return this.memory.get(hash) ?? null;
  }

  get memoryEntries(): number {
    return this.memory.size;
  }

  /**
   * Manifest, then every crown from memory, the persistent store, or (for any miss) one
   * blob request. Concurrent loads of the same blob share one request.
   */
  async loadSession(source: GeometrySource): Promise<SessionGeometry> {
    const manifest = await source.getGeometryManifest();
    validateManifest(manifest);
    const sourceBinding =
      manifest.screen2_final_case_manifest_sha256 ??
      manifest.screen2_automatic_draft_sha256 ??
      "";
    const key = `${manifest.session_id}:${sourceBinding}:${manifest.blob_sha256}`;
    const running = this.inflight.get(key);
    if (running) return running;
    const task = this.resolve(source, manifest).finally(() => this.inflight.delete(key));
    this.inflight.set(key, task);
    return task;
  }

  private async resolve(
    source: GeometrySource,
    manifest: GeometryManifest,
  ): Promise<SessionGeometry> {
    const stats: GeometryLoadStats = {
      crowns: manifest.crowns.length,
      fromMemory: 0,
      fromPersistent: 0,
      fromNetwork: 0,
      blobFetches: 0,
      blobBytes: 0,
    };
    const resolved = new Map<ToothRef, CrownGeometry>();
    const missing: ManifestCrown[] = [];
    const cached = await Promise.all(
      manifest.crowns.map(async (crown) => {
        const memory = this.memoryHit(crown);
        if (memory) return { crown, geometry: memory, source: "memory" as const };
        const persistent = await this.persistentHit(crown);
        return {
          crown,
          geometry: persistent,
          source: persistent ? ("persistent" as const) : ("missing" as const),
        };
      }),
    );
    for (const entry of cached) {
      if (entry.geometry) {
        resolved.set(entry.crown.tooth_ref, entry.geometry);
        if (entry.source === "memory") stats.fromMemory += 1;
        else stats.fromPersistent += 1;
      } else {
        missing.push(entry.crown);
      }
    }
    if (missing.length > 0) {
      const blob = await source.getGeometryBlob(manifest);
      stats.blobFetches += 1;
      stats.blobBytes = blob.byteLength;
      if (blob.byteLength !== manifest.blob_byte_length) {
        throw new GeometryCacheError("geometry_blob_length", {
          expected: manifest.blob_byte_length,
          actual: blob.byteLength,
        });
      }
      const actual = await sha256Hex(blob);
      if (actual !== manifest.blob_sha256) {
        throw new GeometryCacheError("geometry_blob_hash_mismatch", {
          expected: manifest.blob_sha256,
          actual,
        });
      }
      const bytes = new Uint8Array(blob);
      const downloaded = await Promise.all(
        missing.map(async (crown) => {
          const segment = bytes.subarray(crown.byte_offset, crown.byte_offset + crown.byte_length);
          const geometry = await verifiedSegment(crown, segment);
          return { crown, segment, geometry };
        }),
      );
      for (const { crown, geometry } of downloaded) {
        this.remember(geometry);
        resolved.set(crown.tooth_ref, geometry);
        stats.fromNetwork += 1;
      }
      await Promise.all(downloaded.map(({ geometry, segment }) => this.store(geometry, segment)));
      await this.prunePersistent();
    }
    const crowns = new Map<ToothRef, CrownGeometry>();
    for (const crown of manifest.crowns)
      crowns.set(crown.tooth_ref, resolved.get(crown.tooth_ref)!);
    return {
      sessionId: manifest.session_id,
      blobSha256: manifest.blob_sha256,
      manifest,
      crowns,
      stats,
    };
  }

  private memoryHit(crown: ManifestCrown): CrownGeometry | null {
    const hit = this.memory.get(crown.crown_binding_sha256);
    if (!hit) return null;
    if (
      hit.toothRef !== crown.tooth_ref ||
      hit.vertexCount !== crown.vertex_count ||
      hit.faceCount !== crown.face_count
    ) {
      return null;
    }
    this.memory.delete(crown.crown_binding_sha256);
    this.memory.set(crown.crown_binding_sha256, hit);
    return hit;
  }

  private async persistentHit(crown: ManifestCrown): Promise<CrownGeometry | null> {
    if (!this.persistent) return null;
    let record: StoredCrownSegment | null = null;
    try {
      record = await this.persistent.get(crown.crown_binding_sha256);
    } catch {
      return null;
    }
    if (!record) return null;
    try {
      if (
        record.format !== CROWN_SEGMENT_FORMAT ||
        record.crown_binding_sha256 !== crown.crown_binding_sha256 ||
        record.tooth_ref !== crown.tooth_ref ||
        record.vertex_count !== crown.vertex_count ||
        record.face_count !== crown.face_count
      ) {
        throw new GeometryCacheError("stored_segment_mismatch");
      }
      const geometry = await verifiedSegment(crown, new Uint8Array(record.segment));
      this.remember(geometry);
      await this.persistent.put({ ...record, last_used_at: this.now() }).catch(() => undefined);
      return geometry;
    } catch {
      await this.persistent.delete(crown.crown_binding_sha256).catch(() => undefined);
      return null;
    }
  }

  private remember(geometry: CrownGeometry): void {
    if (this.memory.has(geometry.crownBindingSha256)) return;
    this.memory.set(geometry.crownBindingSha256, geometry);
    this.memoryBytes += geometry.byteLength;
    for (const [hash, entry] of this.memory) {
      if (this.memoryBytes <= this.memoryLimit || this.memory.size <= 1) break;
      this.memory.delete(hash);
      this.memoryBytes -= entry.byteLength;
    }
  }

  private async store(geometry: CrownGeometry, segment: Uint8Array): Promise<void> {
    if (!this.persistent) return;
    const record: StoredCrownSegment = {
      crown_binding_sha256: geometry.crownBindingSha256,
      tooth_ref: geometry.toothRef,
      vertex_count: geometry.vertexCount,
      face_count: geometry.faceCount,
      segment: segment.slice().buffer,
      byte_length: segment.byteLength,
      last_used_at: this.now(),
      format: CROWN_SEGMENT_FORMAT,
    };
    await this.persistent.put(record).catch(() => undefined);
  }

  /** LRU eviction only; entries are immutable and never invalidated. */
  private async prunePersistent(): Promise<void> {
    if (!this.persistent) return;
    let records: StoredCrownSegment[];
    try {
      records = await this.persistent.list();
    } catch {
      return;
    }
    let total = records.reduce((sum, record) => sum + record.byte_length, 0);
    for (const record of records.sort((a, b) => a.last_used_at - b.last_used_at)) {
      if (total <= this.persistentLimit) break;
      await this.persistent.delete(record.crown_binding_sha256).catch(() => undefined);
      total -= record.byte_length;
    }
  }
}

export function createMemoryGeometryStore(): GeometryStore {
  const records = new Map<Sha256, StoredCrownSegment>();
  return {
    async get(hash) {
      return records.get(hash) ?? null;
    },
    async put(record) {
      records.set(record.crown_binding_sha256, record);
    },
    async delete(hash) {
      records.delete(hash);
    },
    async list() {
      return [...records.values()];
    },
  };
}

export const GEOMETRY_DB_NAME = "alignerstudio-screen3-geometry";
export const GEOMETRY_DB_STORE = "crowns";

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export function createIndexedDbGeometryStore(factory: IDBFactory = indexedDB): GeometryStore {
  const open = new Promise<IDBDatabase>((resolve, reject) => {
    const request = factory.open(GEOMETRY_DB_NAME, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(GEOMETRY_DB_STORE)) {
        db.createObjectStore(GEOMETRY_DB_STORE, { keyPath: "crown_binding_sha256" });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  const run = async <T>(
    mode: IDBTransactionMode,
    task: (store: IDBObjectStore) => IDBRequest<T>,
  ) => {
    const db = await open;
    return requestToPromise(
      task(db.transaction(GEOMETRY_DB_STORE, mode).objectStore(GEOMETRY_DB_STORE)),
    );
  };
  return {
    get: (hash) =>
      run<StoredCrownSegment | undefined>("readonly", (store) => store.get(hash)).then(
        (record) => record ?? null,
      ),
    put: (record) => run("readwrite", (store) => store.put(record)).then(() => undefined),
    delete: (hash) => run("readwrite", (store) => store.delete(hash)).then(() => undefined),
    list: () => run<StoredCrownSegment[]>("readonly", (store) => store.getAll()),
  };
}

let browserStore: GeometryStore | null | undefined;

/** Production persistent store; tests inject their own and never open IndexedDB. */
export function browserGeometryStore(): GeometryStore | null {
  if (import.meta.env.MODE === "test") return null;
  if (typeof indexedDB === "undefined") return null;
  if (browserStore === undefined) {
    try {
      browserStore = createIndexedDbGeometryStore();
    } catch {
      browserStore = null;
    }
  }
  return browserStore;
}
