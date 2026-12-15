import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { VerifyReview, VerifyReviewTooth } from "./verifyReview";
import { ToothNumberingPanel } from "./ToothNumberingPanel";

function tooth(
  id: string,
  sequence: number,
  fdi: number,
  identityState: string,
): VerifyReviewTooth {
  const requiresReview = identityState === "requires_review";
  return {
    tooth_instance_id: id,
    arch: "lower",
    sequence_index: sequence,
    model_proposed: { fdi_candidate: fdi, identity_state: identityState, reasons: [] },
    status: requiresReview ? "requires_review" : "verified",
    fdi: requiresReview ? null : fdi,
    proposed_fdi: fdi,
    decision: null,
  };
}

function review(): VerifyReview {
  return {
    schema: "verify_review/v1",
    case_id: "case",
    state: "open",
    problems: [],
    previous_review_invalidated: false,
    bindings: {},
    teeth: [
      tooth("lower:instance:34", 0, 34, "verified"),
      tooth("lower:instance:36", 1, 36, "verified"),
      tooth("lower:instance:46", 2, 46, "requires_review"),
      tooth("lower:instance:47", 3, 47, "requires_review"),
      tooth("lower:instance:48", 4, 48, "requires_review"),
    ],
    absent_fdi: {},
    summary: {},
    gate: { passed: false, blockers: [] },
    review_sha256: "review",
    acceptance: null,
    clinical_validation: "NOT_ESTABLISHED",
  };
}

describe("ToothNumberingPanel missing FDI confirmation", () => {
  it("asks only about lower FDI 35 and batch-confirms the current 46–48 proposals on Yes", async () => {
    const onSetMissingFdi = vi.fn().mockResolvedValue(true);
    render(
      <ToothNumberingPanel
        review={review()}
        onSetMissingFdi={onSetMissingFdi}
      />,
    );

    expect(screen.getByRole("dialog")).toHaveTextContent("Is FDI 35 missing from the lower arch?");
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() => {
      expect(onSetMissingFdi).toHaveBeenCalledWith(
        "lower",
        35,
        "set",
        ["lower:instance:46", "lower:instance:47", "lower:instance:48"],
      );
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("does not save a decision when the doctor chooses No", () => {
    const onSetMissingFdi = vi.fn();
    render(
      <ToothNumberingPanel
        review={review()}
        onSetMissingFdi={onSetMissingFdi}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "No" }));

    expect(onSetMissingFdi).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("does not ask again when lower FDI 35 is already recorded missing", () => {
    const currentReview = review();
    currentReview.absent_fdi = { lower: [35] };
    render(
      <ToothNumberingPanel
        review={currentReview}
        absentFdi={currentReview.absent_fdi}
        onSetMissingFdi={vi.fn()}
      />,
    );

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
