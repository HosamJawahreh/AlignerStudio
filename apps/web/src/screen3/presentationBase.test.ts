import { describe, expect, it } from "vitest";
import {
  appendPresentationBase,
  resolveArchPresentationContext,
} from "./presentationBase";

describe("Screen 3 presentation base composition", () => {
  it("combines preview faces into the context material pass", () => {
    const base = {
      arch: "upper" as const,
      vertices: [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
      ] as [number, number, number][],
      faces: [[0, 1, 2]] as [number, number, number][],
    };
    const context = {
      arch: "upper" as const,
      positions: new Float32Array([2, 0, 0, 3, 0, 0, 2, 1, 0]),
      index: new Uint32Array([0, 1, 2]),
    };

    const combined = appendPresentationBase(context, base);

    expect(combined.positions).toHaveLength(18);
    expect(combined.index).toEqual(new Uint32Array([0, 1, 2, 3, 4, 5]));
    expect(combined.baseFaceStart).toBeUndefined();
    expect(context.positions).toHaveLength(9);
    expect(context.index).toEqual(new Uint32Array([0, 1, 2]));
  });

  it("uses the source-bound scan context instead of layering the preview over it", () => {
    const context = {
      arch: "upper" as const,
      positions: new Float32Array([0, 0, 0]),
      index: new Uint32Array(),
    };
    const base = {
      arch: "upper" as const,
      vertices: [[0, 0, 0]] as [number, number, number][],
      faces: [[0, 0, 0]] as [number, number, number][],
    };

    expect(resolveArchPresentationContext(context, base)).toEqual({
      geometry: context,
      previewUsed: false,
      invalid: false,
    });
  });
});
