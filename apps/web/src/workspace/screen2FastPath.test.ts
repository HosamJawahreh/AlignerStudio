import { describe, expect, it } from "vitest";
import { shouldMountScreen3 } from "../screen3/screen3Entry";
import { createAutomaticScreen3Handoff } from "./screen2FastPath";

describe("Screen 2 automatic Screen 3 fast path", () => {
  it("creates a handoff token only while the current case and scans still match", () => {
    const handoff = createAutomaticScreen3Handoff({
      caseId: "case-1",
      sourceKey: "case-1|source-hashes",
      isCurrent: () => true,
    });

    expect(handoff).toEqual({ caseId: "case-1", sourceKey: "case-1|source-hashes" });
  });

  it("does not create a handoff for stale case or scan state", () => {
    const handoff = createAutomaticScreen3Handoff({
      caseId: "case-1",
      sourceKey: "case-1|old-source-hashes",
      isCurrent: () => false,
    });

    expect(handoff).toBeNull();
  });

  it("mounts Screen 3 for a current automatic planning handoff without claiming acceptance", () => {
    expect(
      shouldMountScreen3({
        workspace: "treatment-setup",
        activeCaseId: "case-1",
        screen2AcceptedCurrent: false,
        automaticPlanningHandoffCurrent: true,
        format2CaseId: null,
      }),
    ).toBe(true);
  });
});
