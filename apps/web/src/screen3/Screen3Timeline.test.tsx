import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Screen3Timeline } from "./Screen3Timeline";
import { createPlanningStore } from "./planningStore";
import type { Screen3Api } from "./api";

describe("Screen3Timeline staging layers", () => {
  it("keeps the layer control available when no tool is focused", () => {
    const planning = createPlanningStore({ caseId: "case" } as Screen3Api);
    planning.store.setState({
      phase: "ready",
      staging: {
        case_id: "case",
        session_id: "session",
        session_status: "ACTIVE",
        head_version_id: "version",
        is_head_version: true,
        coordinate_space: "S",
        units: "mm",
        pose_encoding: [],
        geometry_included: false,
        convention_config: {
          config_id: "config",
          rotation_sign: 1,
          rotation_sign_status: "test",
          l0_delta_semantics_status: "test",
          stage_limit_translation_mm: 0.25,
          stage_limit_rotation_deg: 2,
          stage_limit_vertex_mm: null,
          stage_limits_clinical_limit: false,
          timing_mode: "SYNCHRONOUS",
          timing_status: "requires_review",
          source: "test",
          schema: "test",
          clinical_dof_convention: "test",
        },
        staging_id: "staging",
        version_id: "version",
        pose_set_hash: "pose-set",
        convention_config_id: "config",
        algorithm: "test",
        stage_count: 2,
        first_stage_id: "start",
        last_stage_id: "target",
        tooth_order: [],
        excluded: [],
        required_stages: {},
        timing: {},
        limits: {},
        truth_label: "COMPUTED",
        clinically_verified: false,
        roles: [],
        pivots_mm: [],
        stages: [
          { stage_id: "start", index: 0, parent_stage_id: null, factors: [], poses: [] },
          { stage_id: "target", index: 1, parent_stage_id: "start", factors: [], poses: [] },
        ],
      },
    });

    render(
      <Screen3Timeline
        planning={planning}
        focus={null}
        advanced={false}
        onAdvanced={() => undefined}
      />,
    );

    expect(screen.getByRole("button", { name: "Staging layers" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });
});
