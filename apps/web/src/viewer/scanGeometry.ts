/**
 * Parse an imported scan once per ArrayBuffer.
 * The cached geometry is shared. Callers must not dispose it.
 */

import * as THREE from "three";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";

const scanCache = new WeakMap<ArrayBuffer, THREE.BufferGeometry>();

export function sniffScanFormat(buffer: ArrayBuffer): "stl" | "ply" | "obj" | "unknown" {
  const head = new TextDecoder()
    .decode(buffer.slice(0, Math.min(buffer.byteLength, 256)))
    .trimStart()
    .toLowerCase();
  if (head.startsWith("ply")) return "ply";
  if (buffer.byteLength >= 84) {
    const count = new DataView(buffer).getUint32(80, true);
    if (count > 0 && 84 + count * 50 === buffer.byteLength) return "stl";
  }
  if (head.startsWith("solid")) return "stl";
  if (/^(v |vn |vt |f |o |g |#|mtllib|usemtl)/.test(head)) return "obj";
  return "unknown";
}

function geometryFromObj(text: string): THREE.BufferGeometry | null {
  const group = new OBJLoader().parse(text);
  const parts: THREE.BufferGeometry[] = [];
  group.traverse((object) => {
    if (object instanceof THREE.Mesh && object.geometry instanceof THREE.BufferGeometry) {
      parts.push(object.geometry);
    }
  });
  if (parts.length === 0) return null;
  if (parts.length === 1) return parts[0];
  const merged = new THREE.BufferGeometry();
  const positions: number[] = [];
  for (const part of parts) {
    const attribute = part.getAttribute("position");
    if (!attribute) continue;
    for (let index = 0; index < attribute.count; index += 1) {
      positions.push(attribute.getX(index), attribute.getY(index), attribute.getZ(index));
    }
  }
  if (positions.length < 9) return null;
  merged.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  return merged;
}

function parseFresh(buffer: ArrayBuffer): THREE.BufferGeometry | null {
  const format = sniffScanFormat(buffer);
  if (format === "stl") {
    return new STLLoader().parse(buffer.slice(0));
  }
  const text = new TextDecoder().decode(buffer);
  if (format === "ply") return new PLYLoader().parse(text);
  if (format === "obj") return geometryFromObj(text);
  return null;
}

/** Returns the cached geometry for this buffer, or null when the bytes are not a mesh. */
export function parseImportedScan(buffer: ArrayBuffer): THREE.BufferGeometry | null {
  const cached = scanCache.get(buffer);
  if (cached) return cached;
  let geometry: THREE.BufferGeometry | null = null;
  try {
    geometry = parseFresh(buffer);
  } catch {
    return null;
  }
  const count = geometry?.getAttribute("position")?.count ?? 0;
  if (!geometry || count < 3) return null;
  if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
  geometry.userData.sharedImportedScan = true;
  scanCache.set(buffer, geometry);
  return geometry;
}
