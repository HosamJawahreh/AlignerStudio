import { describe, expect, it } from "vitest";
import { maskReviewedSourceInstances, type LabeledSourceArch } from "./labeledSourceSurface";

describe("reviewed source segment mask", () => {
  it("hides only the excluded instance without changing frozen source labels", () => {
    const lower: LabeledSourceArch = {
      arch: "lower",
      vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
      faces: [[0, 1, 2], [0, 2, 1], [1, 2, 0]],
      vertexLabels: [15, 10, -1],
      faceLabels: [15, 10, -1],
      visibleFaceMask: [true, false, true],
    };
    const result = maskReviewedSourceInstances([lower], { lower: 15 });
    expect(result?.[0]?.visibleFaceMask).toEqual([false, false, true]);
    expect(lower.faceLabels).toEqual([15, 10, -1]);
    expect(lower.visibleFaceMask).toEqual([true, false, true]);
  });
});
