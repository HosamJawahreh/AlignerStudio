/**
 * Compact local Segment workspace transport.
 * Prepare Scans → Segmentation → Rebuild Scans → Verify Teeth
 * Processing (segmenting / rebuilding) is overlay state, not a step rail entry.
 */

import {
  SEGMENT_WORKSPACE_STEPS,
  type SegmentWorkspaceStep,
  type SegmentWorkspaceStepId,
} from "./segmentWorkspaceSteps";

export type SegmentationWorkflowStepId = SegmentWorkspaceStepId;
export type SegmentationWorkflowStep = SegmentWorkspaceStep;

/** @deprecated Prefer SEGMENT_WORKSPACE_STEPS */
export const SEGMENTATION_WORKFLOW_STEPS = SEGMENT_WORKSPACE_STEPS;

export interface WorkflowTransportProps {
  /** @deprecated Prefer `activeStepId` + step rail. */
  currentLabel?: string;
  activeStepId?: SegmentWorkspaceStepId;
  steps?: readonly SegmentWorkspaceStep[];
  detail?: string | null;
  previousLabel?: string | null;
  onPrevious?: () => void;
  nextLabel?: string | null;
  onNext?: () => void;
  nextDisabled?: boolean;
  hideNext?: boolean;
  rebuilding?: boolean;
  rebuildMessage?: string | null;
  onSelectStep?: (id: SegmentWorkspaceStepId) => void;
  /** Steps whose own result is valid for the current inputs (✓). Position alone never checks. */
  completedSteps?: readonly SegmentWorkspaceStepId[];
}

export function WorkflowTransport({
  currentLabel,
  activeStepId,
  steps = SEGMENT_WORKSPACE_STEPS,
  detail = null,
  previousLabel = "Previous",
  onPrevious,
  nextLabel = "Next",
  onNext,
  nextDisabled = false,
  hideNext = false,
  rebuilding = false,
  rebuildMessage = null,
  onSelectStep,
  completedSteps = [],
}: WorkflowTransportProps): JSX.Element {
  const activeIndex = Math.max(
    0,
    steps.findIndex((step) => step.id === activeStepId),
  );
  const resolvedCurrent =
    steps.find((step) => step.id === activeStepId)?.label ?? currentLabel ?? "Segment";

  return (
    <div
      className={`cad-workflow-transport is-local-steps${rebuilding ? " is-rebuilding" : ""}`}
      data-testid="cad-workflow-transport"
      data-active-step={activeStepId ?? "edit-scans"}
    >
      {rebuilding ? (
        <div className="cad-workflow-transport-progress" data-testid="transport-rebuilding">
          <strong>Working…</strong>
          <p>{rebuildMessage ?? "Updating the dental model. Please wait."}</p>
          <progress />
        </div>
      ) : (
        <>
          <button
            type="button"
            className="cad-transport-nav secondary-button"
            data-testid="transport-previous"
            disabled={!onPrevious}
            onClick={onPrevious}
          >
            ← {previousLabel ?? "Previous"}
          </button>

          <ol className="cad-local-steps" data-testid="transport-local-steps">
            {steps.map((step, index) => {
              const state =
                index < activeIndex ? "done" : index === activeIndex ? "current" : "upcoming";
              const interactive = Boolean(onSelectStep) && index <= activeIndex;
              const complete = completedSteps.includes(step.id);
              return (
                <li key={step.id} className={`cad-local-step is-${state}`}>
                  <button
                    type="button"
                    className="cad-local-step-btn"
                    data-testid={`transport-step-${step.id}`}
                    data-state={state}
                    data-complete={complete ? "true" : "false"}
                    disabled={!interactive}
                    onClick={() => onSelectStep?.(step.id)}
                  >
                    <span className={`cad-local-step-index${complete ? " is-complete" : ""}`}>
                      {complete ? "✓" : index + 1}
                    </span>
                    <span className="cad-local-step-label">{step.label}</span>
                  </button>
                </li>
              );
            })}
          </ol>

          <span className="sr-only" data-testid="transport-current-step">
            {resolvedCurrent}
          </span>
          {detail ? <span className="sr-only" data-testid="transport-detail">{detail}</span> : null}

          {!hideNext ? (
            <button
              type="button"
              className="cad-transport-nav primary-button"
              data-testid="transport-next"
              disabled={nextDisabled || !onNext}
              onClick={onNext}
            >
              {nextLabel ?? "Next"} →
            </button>
          ) : null}
        </>
      )}
    </div>
  );
}
