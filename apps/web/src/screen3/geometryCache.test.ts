import { describe, expect, it } from "vitest";
import {
  CROWN_SEGMENT_FORMAT,
  GEOMETRY_MANIFEST_SCHEMA,
  GeometryCache,
  crownBindingSha256,
  sha256Hex,
  type GeometryStore,
  type StoredCrownSegment,
} from "./geometryCache";
import type { GeometryManifest, ManifestCrown } from "./types";

function triangleSegment(offset: number): Uint8Array {
  const segment = new Uint8Array(48);
  const positions = new Float32Array([
    offset,
    0,
    0,
    offset + 1,
    0,
    0,
    offset,
    1,
    0,
  ]);
  const indices = new Uint32Array([0, 1, 2]);
  segment.set(new Uint8Array(positions.buffer));
  segment.set(new Uint8Array(indices.buffer), positions.byteLength);
  return segment;
}

describe("GeometryCache", () => {
  it("checks persistent crown entries concurrently", async () => {
    const segments = [triangleSegment(0), triangleSegment(2)];
    const crowns: ManifestCrown[] = [];
    const records = new Map<string, StoredCrownSegment>();
    let offset = 0;
    for (let index = 0; index < segments.length; index += 1) {
      const toothRef = `lower:instance:${index + 1}`;
      const segment = segments[index];
      const hash = await crownBindingSha256(toothRef, segment);
      crowns.push({
        tooth_ref: toothRef,
        crown_binding_sha256: hash,
        vertex_count: 3,
        face_count: 1,
        byte_offset: offset,
        byte_length: segment.byteLength,
        vertices_byte_offset: offset,
        vertices_byte_length: 36,
        faces_byte_offset: offset + 36,
        faces_byte_length: 12,
        arch: "lower",
        role_at_stage0: "ACTIVE",
        accepted_fdi: null,
        url: "",
      });
      records.set(hash, {
        crown_binding_sha256: hash,
        tooth_ref: toothRef,
        vertex_count: 3,
        face_count: 1,
        segment: segment.slice().buffer,
        byte_length: segment.byteLength,
        last_used_at: 0,
        format: CROWN_SEGMENT_FORMAT,
      });
      offset += segment.byteLength;
    }
    const blob = new Uint8Array(
      segments.reduce((total, segment) => total + segment.length, 0),
    );
    let blobOffset = 0;
    for (const segment of segments) {
      blob.set(segment, blobOffset);
      blobOffset += segment.byteLength;
    }
    const manifest: GeometryManifest = {
      schema: GEOMETRY_MANIFEST_SCHEMA,
      case_id: "case",
      session_id: "a".repeat(64),
      session_status: "ACTIVE",
      coordinate_space: "S",
      units: "mm",
      byte_order: "little",
      vertex_dtype: "float32",
      face_dtype: "uint32",
      vertex_components: 3,
      face_components: 3,
      order: "manifest",
      crown_hash: { algorithm: "sha256", input: "test" },
      immutable: true,
      stage_transport: "pose_only",
      screen2_final_case_manifest_sha256: "b".repeat(64),
      blob_sha256: await sha256Hex(blob),
      blob_byte_length: blob.byteLength,
      blob_url: "/geometry",
      crowns,
    };

    let activeReads = 0;
    let maxConcurrentReads = 0;
    const store: GeometryStore = {
      async get(hash) {
        activeReads += 1;
        maxConcurrentReads = Math.max(maxConcurrentReads, activeReads);
        await new Promise((resolve) => setTimeout(resolve, 0));
        activeReads -= 1;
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
    const loaded = await new GeometryCache({ persistent: store }).loadSession({
      async getGeometryManifest() {
        return manifest;
      },
      async getGeometryBlob() {
        throw new Error("unexpected_geometry_blob_request");
      },
    });

    expect(loaded.stats.fromPersistent).toBe(2);
    expect(maxConcurrentReads).toBe(2);
  });
});
