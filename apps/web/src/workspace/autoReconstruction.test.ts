import { describe, expect, it } from "vitest";
import { shouldAutoAdvanceToScreen3 } from "./autoReconstruction";

describe("shouldAutoAdvanceToScreen3", () => {
  it("advances for a restored current segmentation result", () => {
    expect(
      shouldAutoAdvanceToScreen3({
        mode: "automatic",
        doctor: true,
        step: "auto-segmentation",
        segmentationKey: "case|segmentation",
        segmentationCurrent: true,
        segmentationPhase: "ready",
        alreadyAdvancedKey: null,
      }),
    ).toBe(true);
  });

  it("does not re-enter Screen 3 after returning to Screen 2 for the same result", () => {
    expect(
      shouldAutoAdvanceToScreen3({
        mode: "automatic",
        doctor: true,
        step: "auto-segmentation",
        segmentationKey: "case|segmentation",
        segmentationCurrent: true,
        segmentationPhase: "ready",
        alreadyAdvancedKey: "case|segmentation",
      }),
    ).toBe(false);
  });
});
