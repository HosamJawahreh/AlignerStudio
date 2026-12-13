/**
 * Verify Teeth tools: view controls and the selected tooth's inspector. Review only — the doctor
 * can confirm a proposed number, set a different number, or mark the tooth missing. No geometry
 * editing lives here.
 */

import { useEffect, useState } from "react";
import type { VerifyReview, VerifyReviewTooth } from "./verifyReview";
import { numberOptions, verifyInspector } from "./verifyReview";

export interface VerifyTeethToolsProps {
  review: VerifyReview | null;
  selectedTooth: VerifyReviewTooth | null;
  busy?: boolean;
  error?: string | null;
  onFit: () => void;
  onIsolate?: () => void;
  isolateActive?: boolean;
  onConfirm: (toothInstanceId: string) => void;
  onSetNumber: (toothInstanceId: string, fdi: number) => void;
  onMarkMissing: (toothInstanceId: string) => void;
  onUndo: (toothInstanceId: string) => void;
  /** Automation has stopped here. The doctor must review and accept before anything continues. */
  reviewRequired?: boolean;
}

function stopUiEvent(event: { preventDefault: () => void; stopPropagation: () => void }): void {
  event.preventDefault();
  event.stopPropagation();
}

export function VerifyTeethTools({
  review,
  selectedTooth,
  busy = false,
  error = null,
  onFit,
  onIsolate,
  isolateActive = false,
  onConfirm,
  onSetNumber,
  onMarkMissing,
  onUndo,
  reviewRequired = false,
}: VerifyTeethToolsProps): JSX.Element {
  const inspector = verifyInspector(selectedTooth);
  const [picking, setPicking] = useState(false);
  const toothId = inspector?.toothInstanceId ?? null;
  useEffect(() => setPicking(false), [toothId]);
  const options = review && selectedTooth && picking ? numberOptions(review, selectedTooth) : [];

  return (
    <div
      className="cad-contextual-tools is-minimal is-overlay is-verify"
      data-testid="verify-teeth-tools"
      data-tool-context="verify"
    >
      <div className="cad-contextual-tools-label">Verify Teeth</div>
      {reviewRequired ? (
        <p className="cad-tool-status" data-testid="verify-review-required">
          Review the teeth and accept them before continuing.
        </p>
      ) : null}
      <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
        {selectedTooth && onIsolate ? (
          <button
            type="button"
            className={`cad-tool-btn ${isolateActive ? "is-active" : ""}`}
            data-testid="tool-isolate"
            onPointerDown={stopUiEvent}
            onClick={(event) => {
              stopUiEvent(event);
              onIsolate();
            }}
          >
            Isolate
          </button>
        ) : null}
        <button
          type="button"
          className="cad-tool-btn"
          data-testid="tool-fit-all"
          onPointerDown={stopUiEvent}
          onClick={(event) => {
            stopUiEvent(event);
            onFit();
          }}
        >
          Fit
        </button>
      </div>
      {inspector ? (
        <div
          className="cad-verify-inspector"
          data-testid="verify-inspector"
          data-status={inspector.status}
        >
          <strong className="cad-verify-inspector-title">{inspector.title}</strong>
          <dl className="cad-verify-inspector-facts">
            <dt>FDI</dt>
            <dd data-testid="verify-inspector-number">{inspector.numberLabel}</dd>
            <dt>Arch</dt>
            <dd>{inspector.arch}</dd>
            <dt>Identity</dt>
            <dd>
              <span
                className={`cad-verify-status is-${inspector.status}`}
                data-testid="verify-inspector-status"
              >
                {inspector.identityStatus}
              </span>
            </dd>
            <dt>Review</dt>
            <dd data-testid="verify-inspector-review">{inspector.reviewState}</dd>
          </dl>
          {inspector.reasons.map((reason) => (
            <p key={reason} className="cad-tool-status" data-testid="verify-inspector-reason">
              {reason}
            </p>
          ))}
          <div className="cad-verify-inspector-actions">
            {inspector.canConfirm && selectedTooth ? (
              <button
                type="button"
                className="cad-tool-btn is-emphasis"
                data-testid="verify-confirm"
                disabled={busy}
                onClick={() => onConfirm(inspector.toothInstanceId)}
              >
                Confirm {selectedTooth.proposed_fdi}
              </button>
            ) : null}
            {!inspector.isMissing ? (
              <button
                type="button"
                className={`cad-tool-btn ${picking ? "is-active" : ""}`}
                data-testid="verify-change-number"
                disabled={busy}
                onClick={() => setPicking((open) => !open)}
              >
                Change number
              </button>
            ) : null}
            {inspector.isMissing ? (
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="verify-restore"
                disabled={busy}
                onClick={() => onUndo(inspector.toothInstanceId)}
              >
                Restore tooth
              </button>
            ) : (
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="verify-mark-missing"
                disabled={busy}
                onClick={() => onMarkMissing(inspector.toothInstanceId)}
              >
                Mark missing
              </button>
            )}
            {inspector.canUndo && !inspector.isMissing ? (
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="verify-undo"
                disabled={busy}
                onClick={() => onUndo(inspector.toothInstanceId)}
              >
                Undo change
              </button>
            ) : null}
          </div>
          {picking ? (
            <div className="cad-verify-number-picker" data-testid="verify-number-picker">
              {options.map((option) => (
                <button
                  key={option.fdi}
                  type="button"
                  className={`cad-verify-number${option.current ? " is-current" : ""}`}
                  data-testid={`verify-number-${option.fdi}`}
                  disabled={busy || option.taken || option.current}
                  title={option.taken ? "Used by another tooth" : undefined}
                  onClick={() => {
                    setPicking(false);
                    onSetNumber(inspector.toothInstanceId, option.fdi);
                  }}
                >
                  {option.fdi}
                </button>
              ))}
            </div>
          ) : null}
        </div>
      ) : (
        <p className="cad-tool-status" data-testid="verify-status">
          Select a tooth to review its number.
        </p>
      )}
      {error ? (
        <p className="cad-tool-status is-notice" data-testid="verify-error" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}
