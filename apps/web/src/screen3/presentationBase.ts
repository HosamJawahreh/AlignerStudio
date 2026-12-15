import type { ArchContextGeometry } from "./api";
import type { Arch } from "./types";

export interface Screen3PresentationBase {
  arch: Arch;
  vertices: readonly [number, number, number][];
  faces: readonly [number, number, number][];
}

export interface ArchPresentationContextResolution {
  geometry: ArchContextGeometry | null;
  previewUsed: boolean;
  invalid: boolean;
}

/** Prefer source-bound Verify Teeth geometry; use the preview only as a fallback. */
export function resolveArchPresentationContext(
  context: ArchContextGeometry | null,
  base: Screen3PresentationBase | undefined,
): ArchPresentationContextResolution {
  if (context) return { geometry: context, previewUsed: false, invalid: false };
  if (!base) return { geometry: null, previewUsed: false, invalid: false };
  try {
    return {
      geometry: appendPresentationBase(null, base),
      previewUsed: true,
      invalid: false,
    };
  } catch {
    return { geometry: null, previewUsed: false, invalid: true };
  }
}

/** Append the closed Screen 2 preview base to the same presentation surface as the scan context. */
export function appendPresentationBase(
  context: ArchContextGeometry | null,
  base: Screen3PresentationBase,
): ArchContextGeometry {
  const source =
    context ??
    ({
      arch: base.arch,
      positions: new Float32Array(),
      index: new Uint32Array(),
    } satisfies ArchContextGeometry);
  if (
    source.arch !== base.arch ||
    base.vertices.length < 3 ||
    base.faces.length === 0 ||
    base.vertices.some((vertex) => vertex.some((value) => !Number.isFinite(value))) ||
    base.faces.some((face) =>
      face.some((index) => !Number.isInteger(index) || index < 0 || index >= base.vertices.length),
    )
  ) {
    throw new Error("screen3_presentation_base_invalid");
  }

  const positions = new Float32Array(source.positions.length + base.vertices.length * 3);
  positions.set(source.positions);
  let positionOffset = source.positions.length;
  for (const vertex of base.vertices) {
    positions.set(vertex, positionOffset);
    positionOffset += 3;
  }

  const index = new Uint32Array(source.index.length + base.faces.length * 3);
  index.set(source.index);
  let indexOffset = source.index.length;
  const vertexOffset = source.positions.length / 3;
  for (const face of base.faces) {
    index.set(
      face.map((item) => item + vertexOffset),
      indexOffset,
    );
    indexOffset += 3;
  }

  return { ...source, positions, index };
}
