/**
 * UX-3 — Compact contextual tooth inspector for Treatment Setup.
 * Wraps existing InspectionPanel movement semantics without a second store.
 */

import type { MovementSummary, ReviewToothMesh } from "../review/types";
import { TruthBadge } from "../design-system";
import { normalizeProductTruth } from "../design-system/truthState";
import { canTransformTooth, type ToothInteractionState } from "../viewer/toothInteraction";
import { InspectionPanel } from "../components/InspectionPanel";

export interface ToothSetupInspectorProps {
  tooth: ReviewToothMesh | null;
  displayLabel: string;
  draftMovement: MovementSummary | null;
  originalMovement: MovementSummary | null;
  isDirty: boolean;
  interactionState: ToothInteractionState | null;
  prescriptionLocked: boolean;
  onOverridePrescriptionLock?: () => void;
  prescriptionOverrideAvailable: boolean;
  setupVersionLabel?: string | null;
  coordinateFrameNote?: string | null;
  geometricContactSummary?: string | null;
  onDraftChange: (movement: MovementSummary) => void;
  onApply: () => void;
  onCancel: () => void;
  onReset: () => void;
  onToggleLocked: () => void;
  onToggleExcluded: () => void;
  onUndo: () => void;
  onRedo: () => void;
  canUndo: boolean;
  canRedo: boolean;
  geometricBounds?: {
    maxAbsTranslation: number | null;
    maxAbsRotationDegrees: number | null;
    override: boolean;
  } | null;
  onGeometricBoundsChange?: (bounds: {
    maxAbsTranslation: number | null;
    maxAbsRotationDegrees: number | null;
    override: boolean;
  }) => void;
  constraintNotice?: string | null;
  experienceMode: "doctor" | "technical";
}

export function ToothSetupInspector({
  tooth,
  displayLabel,
  draftMovement,
  originalMovement,
  isDirty,
  interactionState,
  prescriptionLocked,
  onOverridePrescriptionLock,
  prescriptionOverrideAvailable,
  setupVersionLabel = null,
  coordinateFrameNote = null,
  geometricContactSummary = null,
  onDraftChange,
  onApply,
  onCancel,
  onReset,
  onToggleLocked,
  onToggleExcluded,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  geometricBounds = null,
  onGeometricBoundsChange,
  constraintNotice = null,
  experienceMode,
}: ToothSetupInspectorProps): JSX.Element {
  if (!tooth) {
    return (
      <aside className="tooth-setup-inspector empty" data-testid="tooth-setup-inspector">
        <span className="eyebrow">Tooth</span>
        <h2>Select a tooth</h2>
        <p>Click the 3D view, map, or table. Gizmo and numeric controls appear here.</p>
      </aside>
    );
  }

  const validationTruth = normalizeProductTruth(tooth.validationStatus) ?? "requires_review";
  const transformAllowed = canTransformTooth(draftMovement) && !prescriptionLocked;

  return (
    <aside className="tooth-setup-inspector" data-testid="tooth-setup-inspector">
      <header className="tooth-setup-inspector-header">
        <div>
          <span className="eyebrow">Selected</span>
          <h2 data-testid="tooth-setup-label">{displayLabel}</h2>
        </div>
        <TruthBadge state={validationTruth} />
      </header>

      <div className="tooth-setup-meta">
        {setupVersionLabel ? <span data-testid="tooth-setup-version">{setupVersionLabel}</span> : null}
        {coordinateFrameNote ? <span data-testid="tooth-setup-frame">{coordinateFrameNote}</span> : null}
        {experienceMode === "technical" && tooth.toothRef ? (
          <span data-testid="tooth-setup-tech-ref">{tooth.toothRef}</span>
        ) : null}
      </div>

      {prescriptionLocked ? (
        <div className="tooth-setup-lock" data-testid="prescription-lock-banner">
          <strong>Prescription lock</strong>
          <p>Movement controls disabled by doctor prescription.</p>
          {prescriptionOverrideAvailable && onOverridePrescriptionLock ? (
            <button
              type="button"
              className="secondary-button"
              data-testid="override-prescription-lock"
              onClick={onOverridePrescriptionLock}
            >
              Override prescription lock
            </button>
          ) : (
            <p className="setup-tool-note">Override requires Path B setup action with override flag.</p>
          )}
        </div>
      ) : null}

      {geometricContactSummary ? (
        <div className="tooth-setup-contact" data-testid="geometric-contact-summary">
          <span className="eyebrow">Geometric contact</span>
          <strong>{geometricContactSummary}</strong>
        </div>
      ) : null}

      <div className="tooth-setup-limits" data-testid="clinical-limits-note">
        Clinical movement limits unavailable
      </div>

      {!transformAllowed && !prescriptionLocked ? (
        <p className="setup-tool-note" data-testid="tooth-transform-blocked">
          {draftMovement?.locked
            ? "Tooth is locked in setup."
            : draftMovement?.excluded
              ? "Tooth is excluded from movement."
              : "Transform unavailable."}
        </p>
      ) : null}

      <InspectionPanel
        tooth={tooth}
        draftMovement={prescriptionLocked ? null : draftMovement}
        originalMovement={originalMovement}
        isDirty={isDirty}
        interactionState={interactionState}
        onDraftChange={prescriptionLocked ? undefined : onDraftChange}
        onApply={prescriptionLocked ? undefined : onApply}
        onCancel={prescriptionLocked ? undefined : onCancel}
        onReset={prescriptionLocked ? undefined : onReset}
        onToggleLocked={onToggleLocked}
        onToggleExcluded={onToggleExcluded}
        onUndo={onUndo}
        onRedo={onRedo}
        canUndo={canUndo}
        canRedo={canRedo}
        embedded
        geometricBounds={geometricBounds}
        onGeometricBoundsChange={onGeometricBoundsChange}
        constraintNotice={constraintNotice}
      />
    </aside>
  );
}
