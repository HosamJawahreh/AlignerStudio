/**
 * Compact doctor workflow bar — CASE…PRODUCTION presentation.
 */

import type { CadDoctorStep } from "./cadDoctorWorkflow";
import type { CadDoctorStepId } from "./cadDoctorWorkflow";

export interface CadWorkflowBarProps {
  caseName: string;
  steps: readonly CadDoctorStep[];
  onSelectStep: (id: CadDoctorStepId) => void;
  nextLabel: string | null;
  onNext?: () => void;
  onToggleTechnical: () => void;
  technicalActive: boolean;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  saveStateLabel?: string | null;
}

export function CadWorkflowBar({
  caseName,
  steps,
  onSelectStep,
  nextLabel,
  onNext,
  onToggleTechnical,
  technicalActive,
  canUndo = false,
  canRedo = false,
  onUndo,
  onRedo,
  saveStateLabel = "Saved",
}: CadWorkflowBarProps): JSX.Element {
  return (
    <div className="cad-workflow-bar" data-testid="cad-workflow-bar">
      <div className="cad-workflow-bar-brand">
        <img src="/assets/AS-logo-wordmark.png" alt="Aligner Studio" />
      </div>
      <div className="cad-workflow-bar-case">
        <span className="eyebrow">Case</span>
        <strong data-testid="cad-workflow-case-name">{caseName}</strong>
      </div>
      <nav className="cad-workflow-bar-steps" aria-label="Treatment workflow">
        {steps.map((step) => (
          <button
            key={step.id}
            type="button"
            className={`cad-workflow-bar-step${step.current ? " is-current" : ""}${
              step.available ? "" : " is-locked"
            }`}
            data-testid={`cad-workflow-step-${step.id}`}
            data-current={step.current ? "true" : "false"}
            disabled={!step.available && !step.current}
            aria-current={step.current ? "step" : undefined}
            onClick={() => onSelectStep(step.id)}
          >
            {step.label}
          </button>
        ))}
      </nav>
      <div className="cad-workflow-bar-actions">
        {onUndo || onRedo ? (
          <div className="cad-workflow-bar-history" role="group" aria-label="History">
            <button
              type="button"
              className="secondary-button"
              data-testid="cad-undo"
              disabled={!canUndo}
              onClick={onUndo}
            >
              Undo
            </button>
            <button
              type="button"
              className="secondary-button"
              data-testid="cad-redo"
              disabled={!canRedo}
              onClick={onRedo}
            >
              Redo
            </button>
          </div>
        ) : null}
        {saveStateLabel ? (
          <span className="cad-workflow-bar-save" data-testid="cad-save-state">
            {saveStateLabel}
          </span>
        ) : null}
        {nextLabel && onNext ? (
          <button
            type="button"
            className="primary-button"
            data-testid="cad-workflow-next"
            onClick={onNext}
          >
            {nextLabel}
          </button>
        ) : null}
        <button
          type="button"
          className="secondary-button"
          data-testid="experience-mode-toggle"
          onClick={onToggleTechnical}
          title={technicalActive ? "Return to doctor view" : "Show technical details"}
        >
          {technicalActive ? "Doctor" : "Technical"}
        </button>
      </div>
    </div>
  );
}
