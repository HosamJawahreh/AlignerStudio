import { describe, expect, it } from "vitest";
import { fdiBadgeText, toothLabels } from "./clinicalText";
import type { CaseToothIdentity } from "../workspace/toothIdentity";

const tooth = {
  tooth_ref: "lower:instance:15",
  arch: "lower" as const,
  accepted_fdi: null,
};

const identity: CaseToothIdentity = {
  key: "run-1",
  byArch: {
    upper: { arch: "upper", state: "not_available" },
    lower: {
      arch: "lower",
      state: "derived",
      source_mesh_sha256: "scan-hash",
      artifact_sha256: "identity-hash",
      records: [
        {
          tooth_instance_id: "lower:instance:15",
          arch: "lower",
          fdi_candidate: 46,
          identity_state: "requires_review",
        },
      ],
    },
  },
};

describe("Screen 3 tooth labels", () => {
  it("formats only FDI labels for compact tooth badges", () => {
    expect(fdiBadgeText("46")).toBe("46");
    expect(fdiBadgeText("46 (review)")).toBe("46");
    expect(fdiBadgeText("Lower 3")).toBeNull();
  });

  it("shows a source-bound FDI candidate with an explicit review qualifier", () => {
    expect(
      toothLabels([tooth], identity, { lower: "scan-hash" }).get(
        tooth.tooth_ref,
      ),
    ).toBe("46 (review)");
  });

  it("matches source identity records that retain the TGNet prefix", () => {
    const tgnetIdentity: CaseToothIdentity = {
      ...identity,
      byArch: {
        ...identity.byArch,
        lower: {
          ...identity.byArch.lower,
          records: identity.byArch.lower.records?.map((record) => ({
            ...record,
            tooth_instance_id: `tgnet:${record.tooth_instance_id}`,
          })),
        },
      },
    };

    expect(
      toothLabels([tooth], tgnetIdentity, { lower: "scan-hash" }).get(tooth.tooth_ref),
    ).toBe("46 (review)");
  });

  it("does not use a candidate when its source scan does not match the plan", () => {
    expect(
      toothLabels([tooth], identity, { lower: "different-scan" }).get(
        tooth.tooth_ref,
      ),
    ).toBe("Lower 15");
  });
});
