/**
 * Compatibility adapter around SegmentWorkspace.
 */

import type { ReactNode } from "react";
import { SegmentWorkspace, type SegmentWorkspaceProps } from "./SegmentWorkspace";
import { coerceSegmentStep, type SegmentWorkspaceStepId } from "./segmentWorkspaceSteps";
import type { EditScansToolId } from "./EditScansTools";
import type { SegmentationToolContext } from "./ContextualSegmentationTools";
import type { AutomatedCaseJourneyProps } from "./AutomatedCaseJourney";

export type SegmentationSubstep = SegmentWorkspaceStepId;

export interface PostSegmentationDeskProps {
  caseName: string;
  onToggleTechnical?: () => void;
  onRequestNewCase?: () => void;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  toolContext?: SegmentationToolContext;
  showUpper: boolean;
  showLower: boolean;
  onToggleUpper: () => void;
  onToggleLower: () => void;
  onFitAll: () => void;
  boundaryEditingAvailable?: boolean;
  reconstructionBusy?: boolean;
  processingMessage?: string | null;
  substep?: string;
  onTransportPrevious?: () => void;
  onTransportNext?: () => void;
  onSelectSubstep?: (id: SegmentWorkspaceStepId) => void;
  nextDisabled?: boolean;
  nextLabel?: string;
  activeEditTool?: EditScansToolId | null;
  onOrient?: () => void;
  onTrim?: () => void;
  onExtrude?: () => void;
  onPinch?: () => void;
  onSculpt?: () => void;
  onSmooth?: () => void;
  onClean?: () => void;
  editScansStatus?: string | null;
  extrudePanel?: ReactNode | null;
  trimPlanePanel?: ReactNode | null;
  segmentation?: SegmentWorkspaceProps["segmentation"];
  autoSegStatus?: string | null;
  autoSegDetails?: readonly string[];
  segmentationReviewAlerts?: readonly string[];
  gingivaSurface?: SegmentWorkspaceProps["gingivaSurface"];
  technicalMode?: boolean;
  reconstruction?: SegmentWorkspaceProps["reconstruction"];
  completedSteps?: SegmentWorkspaceProps["completedSteps"];
  verifyTools?: ReactNode | null;
  numberingPanel?: ReactNode | null;
  identityPreview?: ReactNode | null;
  scanPreparation?: SegmentWorkspaceProps["scanPreparation"];
  archVisibility?: SegmentWorkspaceProps["archVisibility"];
  onArchVisibility?: SegmentWorkspaceProps["onArchVisibility"];
  planPreparation?: SegmentWorkspaceProps["planPreparation"];
  automatedJourney?: AutomatedCaseJourneyProps | null;
  viewport: ReactNode;
}

export function PostSegmentationDesk({
  caseName,
  onRequestNewCase,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  showUpper,
  showLower,
  onToggleUpper,
  onToggleLower,
  onFitAll,
  reconstructionBusy = false,
  processingMessage = null,
  substep = "edit-scans",
  onTransportPrevious,
  onTransportNext,
  onSelectSubstep,
  nextDisabled = false,
  nextLabel = "Next",
  activeEditTool = null,
  onOrient,
  onTrim,
  onExtrude,
  onPinch,
  onSculpt,
  onSmooth,
  onClean,
  editScansStatus = null,
  extrudePanel = null,
  trimPlanePanel = null,
  segmentation = null,
  autoSegStatus = null,
  autoSegDetails,
  segmentationReviewAlerts,
  gingivaSurface,
  technicalMode = false,
  reconstruction = null,
  completedSteps,
  verifyTools = null,
  numberingPanel = null,
  identityPreview = null,
  scanPreparation = null,
  archVisibility,
  onArchVisibility,
  planPreparation = null,
  automatedJourney = null,
  viewport,
  toolContext: _toolContext,
  boundaryEditingAvailable: _boundaryEditingAvailable,
  onToggleTechnical: _onToggleTechnical,
}: PostSegmentationDeskProps): JSX.Element {
  void _toolContext;
  void _boundaryEditingAvailable;
  void _onToggleTechnical;

  const step = coerceSegmentStep(substep);

  return (
    <div data-testid="post-segmentation-desk">
      <SegmentWorkspace
        caseName={caseName}
        onRequestNewCase={onRequestNewCase}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={onUndo}
        onRedo={onRedo}
        substep={step}
        onTransportPrevious={onTransportPrevious}
        onTransportNext={onTransportNext}
        onSelectSubstep={onSelectSubstep}
        nextDisabled={nextDisabled}
        nextLabel={nextLabel}
        showUpper={showUpper}
        showLower={showLower}
        onToggleUpper={onToggleUpper}
        onToggleLower={onToggleLower}
        busy={reconstructionBusy}
        processingMessage={processingMessage}
        activeEditTool={activeEditTool}
        onOrient={onOrient}
        onTrim={onTrim}
        onExtrude={onExtrude}
        onPinch={onPinch}
        onSculpt={onSculpt}
        onSmooth={onSmooth}
        onClean={onClean}
        onFit={onFitAll}
        editScansStatus={editScansStatus}
        extrudePanel={extrudePanel}
        trimPlanePanel={trimPlanePanel}
        segmentation={segmentation}
        autoSegStatus={autoSegStatus}
        autoSegDetails={autoSegDetails}
        segmentationReviewAlerts={segmentationReviewAlerts}
        gingivaSurface={gingivaSurface}
        technicalMode={technicalMode}
        reconstruction={reconstruction}
        completedSteps={completedSteps}
        verifyTools={verifyTools}
        numberingPanel={numberingPanel}
        identityPreview={identityPreview}
        scanPreparation={scanPreparation}
        archVisibility={archVisibility}
        onArchVisibility={onArchVisibility}
        planPreparation={planPreparation}
        automatedJourney={automatedJourney}
        viewport={viewport}
      />
    </div>
  );
}
