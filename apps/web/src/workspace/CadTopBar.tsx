/**
 * Compact CAD top bar shared by the doctor workspaces (Segment, Treatment plan): wordmark, the
 * workspace eyebrow and the case name on the left, a few high-value actions on the right.
 */

import type { ReactNode } from "react";
import { ProcessModeSwitch } from "./ProcessModeSwitch";

export interface CadTopBarProps {
  eyebrow: string;
  caseName: string;
  /** Quiet status text before the actions (for example the save state). */
  status?: ReactNode;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  onRequestNewCase?: () => void;
  /** Replaces the default Undo / Redo pair (a workspace with its own history control). */
  undoRedo?: ReactNode;
  /** Extra actions, placed before New case. */
  extra?: ReactNode;
  /** Center of the bar. Screen 3 uses this for the Review checkpoint. */
  center?: ReactNode;
  testId?: string;
  caseTestId?: string;
  undoTestId?: string;
  redoTestId?: string;
  newCaseTestId?: string;
}

export function CadTopBar({
  eyebrow,
  caseName,
  status = null,
  canUndo = false,
  canRedo = false,
  onUndo,
  onRedo,
  onRequestNewCase,
  undoRedo,
  extra = null,
  center = null,
  testId = "segment-topbar",
  caseTestId,
  undoTestId,
  redoTestId,
  newCaseTestId,
}: CadTopBarProps): JSX.Element {
  return (
    <div className="cad-seg-topbar" data-testid={testId}>
      <div className="cad-seg-topbar-identity">
        <img className="cad-seg-logo" src="/assets/AS-logo-wordmark.png" alt="Aligner Studio" />
        <div>
          <span className="eyebrow">{eyebrow}</span>
          <strong title={caseName} data-testid={caseTestId}>
            {caseName}
          </strong>
        </div>
      </div>
      <ProcessModeSwitch />
      <div className="cad-seg-topbar-actions">
      {center ? <div className="cad-seg-topbar-center">{center}</div> : null}
        {status}
        {undoRedo ?? (
          <>
            <button
              type="button"
              className="text-button"
              data-testid={undoTestId}
              disabled={!canUndo}
              onClick={onUndo}
            >
              Undo
            </button>
            <button
              type="button"
              className="text-button"
              data-testid={redoTestId}
              disabled={!canRedo}
              onClick={onRedo}
            >
              Redo
            </button>
          </>
        )}
        {extra}
        {onRequestNewCase ? (
          <button
            type="button"
            className="secondary-button"
            data-testid={newCaseTestId}
            onClick={onRequestNewCase}
          >
            New case…
          </button>
        ) : null}
      </div>
    </div>
  );
}
