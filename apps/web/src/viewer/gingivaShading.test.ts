import { describe, expect, it } from "vitest";
import { dentalMaterialProfiles } from "./materialProfiles";
import { resolveGingivaPresentationProfile } from "./gingivaShading";

describe("gingiva presentation shading", () => {
  it("uses the prepared base profile for both real and synthetic connected gingiva", () => {
    const preparedBaseProfile = dentalMaterialProfiles.gingivaReal;

    expect(resolveGingivaPresentationProfile("real", preparedBaseProfile)).toBe(
      preparedBaseProfile,
    );
    expect(
      resolveGingivaPresentationProfile("synthetic", preparedBaseProfile),
    ).toBe(preparedBaseProfile);
  });

  it("preserves source-specific shading when no prepared base is shown", () => {
    expect(resolveGingivaPresentationProfile("real")).toBe(
      dentalMaterialProfiles.gingivaReal,
    );
    expect(resolveGingivaPresentationProfile("synthetic")).toBe(
      dentalMaterialProfiles.gingivaVisualization,
    );
  });
});
