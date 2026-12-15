/**
 * SCREEN 2 — Segment CAD workspace.
 * Prepare Scans → Segmentation → Rebuild Scans → Verify Teeth
 * Doctor Mode: no Technical button. One arch selector and the view cube orient every step.
 */

import type { ReactNode } from "react";
import { CadShell } from "./CadShell";
import { CadTopBar } from "./CadTopBar";
import { EditScansTools, type EditScansToolId } from "./EditScansTools";
import { AutoSegmentationTools } from "./AutoSegmentationTools";
import { AutoReconstructionTools, type AutoReconstructionArchRow } from "./AutoReconstructionTools";
import type { AutoReconstructionView } from "./autoReconstruction";
import { ArchVisibilitySelector, type ArchVisibility } from "./ArchVisibilitySelector";
import { AutoScanPreparationOverlay } from "./AutoScanPreparationOverlay";
import { AUTO_PREP_COPY, type AutoScanPreparationView } from "./autoScanPreparation";
import type { AutoSegmentationView } from "./autoSegmentation";
import {
  CadOperationLoader,
  indeterminateLoader,
  type CadOperationLoaderView,
} from "./CadOperationLoader";
import { SEGMENT_WORKSPACE_STEPS, type SegmentWorkspaceStepId } from "./segmentWorkspaceSteps";
import { WorkflowTransport } from "./WorkflowTransport";
import { AutomatedCaseJourney, type AutomatedCaseJourneyProps } from "./AutomatedCaseJourney";
import type { GingivaDesignMode } from "./gingivaDesign";

export interface SegmentWorkspaceProps {
  caseName: string;
  onRequestNewCase?: () => void;
  canUndo?: boolean;
  canRedo?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  substep: SegmentWorkspaceStepId;
  onTransportPrevious?: () => void;
  onTransportNext?: () => void;
  onSelectSubstep?: (id: SegmentWorkspaceStepId) => void;
  nextDisabled?: boolean;
  nextLabel?: string;
  showUpper: boolean;
  showLower: boolean;
  onToggleUpper: () => void;
  onToggleLower: () => void;
  busy?: boolean;
  processingMessage?: string | null;
  activeEditTool?: EditScansToolId | null;
  onOrient?: () => void;
  onTrim?: () => void;
  onExtrude?: () => void;
  onPinch?: () => void;
  onSculpt?: () => void;
  onSmooth?: () => void;
  onClean?: () => void;
  onFit: () => void;
  editScansStatus?: string | null;
  extrudePanel?: ReactNode | null;
  trimPlanePanel?: ReactNode | null;
  /** Segmentation step: Run Auto Segmentation, loader state and Try again. */
  segmentation?: {
    view: AutoSegmentationView;
    onRun?: () => void;
    onRetry?: () => void;
    automatic?: boolean;
    previewOnly?: boolean;
    onResumeProcessing?: () => void;
  } | null;
  autoSegStatus?: string | null;
  autoSegDetails?: readonly string[];
  segmentationReviewAlerts?: readonly string[];
  gingivaSurface?: {
    mode: GingivaDesignMode;
    summary: string | null;
    onModeChange: (mode: GingivaDesignMode) => void;
    baseSummary?: string | null;
    baseLoading?: boolean;
    baseVisible?: boolean;
    baseEdgeProfileMm?: number;
    onBaseEdgeProfileChange?: (value: number) => void;
    onGenerateBase?: (edgeProfileMm?: number) => void;
    onToggleBasePreview?: () => void;
  } | null;
  technicalMode?: boolean;
  /** Rebuild Scans step: Run Auto Rebuild, loader state, per-arch rows and Try again. */
  reconstruction?: {
    view: AutoReconstructionView;
    arches: readonly AutoReconstructionArchRow[];
    status?: string | null;
    onRun?: () => void;
    onRetry?: () => void;
    automatic?: boolean;
  } | null;
  /** Steps whose own result is valid for the current inputs (gold ✓ in the step rail). */
  completedSteps?: readonly SegmentWorkspaceStepId[];
  /** Verify Teeth tool rail (view controls + selected tooth inspector). */
  verifyTools?: ReactNode | null;
  /** Verify Teeth numbering panel with the Accept action. */
  numberingPanel?: ReactNode | null;
  /** Opt-in comparison beside the official run. */
  identityPreview?: ReactNode | null;
  /** Automatic Edit Scans preparation (Edit Scans step only). */
  scanPreparation?: { view: AutoScanPreparationView; onRetry?: () => void } | null;
  /** Upper / Both / Lower visibility selector for every Screen 2 step. */
  archVisibility?: ArchVisibility;
  onArchVisibility?: (value: ArchVisibility) => void;
  /** Verify Teeth → Generate treatment plan: preparation loader over the accepted teeth. */
  planPreparation?: { view: CadOperationLoaderView; onRetry?: () => void } | null;
  automatedJourney?: AutomatedCaseJourneyProps | null;
  viewport: ReactNode;
}

export function SegmentWorkspace({
  caseName,
  onRequestNewCase,
  canUndo = false,
  canRedo = false,
  onUndo,
  onRedo,
  substep,
  onTransportPrevious,
  onTransportNext,
  onSelectSubstep,
  nextDisabled = false,
  nextLabel = "Next",
  showUpper,
  showLower,
  onToggleUpper,
  onToggleLower,
  busy = false,
  processingMessage = null,
  activeEditTool = null,
  onOrient,
  onTrim,
  onExtrude,
  onPinch,
  onSculpt,
  onSmooth,
  onClean,
  onFit,
  editScansStatus = null,
  extrudePanel = null,
  trimPlanePanel = null,
  segmentation = null,
  autoSegStatus = null,
  autoSegDetails,
  segmentationReviewAlerts = [],
  gingivaSurface = null,
  technicalMode = false,
  reconstruction = null,
  completedSteps = [],
  verifyTools = null,
  numberingPanel = null,
  identityPreview = null,
  scanPreparation = null,
  archVisibility,
  onArchVisibility,
  planPreparation = null,
  automatedJourney = null,
  viewport,
}: SegmentWorkspaceProps): JSX.Element {
  const editScans = substep === "edit-scans";
  const prepView = editScans ? (scanPreparation?.view ?? null) : null;
  const prepLocked = Boolean(prepView?.toolsLocked);
  const prepCompleted = Boolean(prepView?.toolsCompleted);
  const prepOverlay = Boolean(prepView?.overlayVisible);
  const segView = substep === "auto-segmentation" ? (segmentation?.view ?? null) : null;
  const segBusy = Boolean(segView?.busy);
  const segBlocksNext = Boolean(segView && !segView.canContinue);
  const reconView = substep === "reconstruction" ? (reconstruction?.view ?? null) : null;
  const reconBusy = Boolean(reconView?.busy);
  const reconBlocksNext = substep === "reconstruction" && !reconView?.canContinue;
  const planView = planPreparation?.view ?? null;
  const planBusy = Boolean(planView?.visible && !planView.failed);
  const activeAutomatedJourney =
    !planBusy && automatedJourney && automatedJourney.activeStepId !== "verify"
      ? automatedJourney
      : null;
  const transportBusy = Boolean(busy && processingMessage);
  const showBusyLoader =
    transportBusy &&
    !activeAutomatedJourney &&
    !prepOverlay &&
    !segView?.visible &&
    !reconView?.visible &&
    !planView?.visible;
  const transportLocked = transportBusy || prepLocked || segBusy || reconBusy || planBusy;
  const prepBlocksNext = Boolean(prepView?.nextDisabled) || segBlocksNext || reconBlocksNext;

  let toolRail: ReactNode = null;
  if (substep === "edit-scans") {
    toolRail = (
      <EditScansTools
        busy={busy || prepLocked}
        completed={prepCompleted}
        completedMessage={AUTO_PREP_COPY.checklistComplete}
        activeTool={activeEditTool}
        onOrient={() => onOrient?.()}
        onTrim={() => onTrim?.()}
        onExtrude={() => onExtrude?.()}
        onPinch={() => onPinch?.()}
        onSculpt={() => onSculpt?.()}
        onSmooth={() => onSmooth?.()}
        onClean={() => onClean?.()}
        onFit={onFit}
        statusMessage={editScansStatus}
      />
    );
  } else if (substep === "auto-segmentation") {
    toolRail = (
      <AutoSegmentationTools
        busy={busy || segBusy}
        ready={Boolean(segView?.canContinue)}
        failed={Boolean(segView?.failed)}
        canRun={Boolean(segView?.canRun)}
        automatic={segmentation?.automatic}
        previewOnly={segmentation?.previewOnly}
        onResumeProcessing={segmentation?.onResumeProcessing}
        onRun={segmentation?.onRun}
        onFit={onFit}
        statusMessage={autoSegStatus}
        details={autoSegDetails}
        technicalMode={technicalMode}
        gingivaSurfaceMode={gingivaSurface?.mode}
        gingivaSurfaceSummary={gingivaSurface?.summary}
        onGingivaSurfaceMode={gingivaSurface?.onModeChange}
        scanBaseDesignSummary={gingivaSurface?.baseSummary}
        scanBaseDesignLoading={gingivaSurface?.baseLoading}
        scanBaseDesignVisible={gingivaSurface?.baseVisible}
        scanBaseEdgeProfileMm={gingivaSurface?.baseEdgeProfileMm}
        onScanBaseEdgeProfileChange={gingivaSurface?.onBaseEdgeProfileChange}
        onGenerateScanBaseDesign={gingivaSurface?.onGenerateBase}
        onToggleScanBaseDesign={gingivaSurface?.onToggleBasePreview}
      />
    );
  } else if (substep === "reconstruction") {
    toolRail = (
      <AutoReconstructionTools
        busy={busy || reconBusy}
        ready={Boolean(reconView?.canContinue)}
        failed={Boolean(reconView?.failed)}
        canRun={Boolean(reconView?.canRun)}
        automatic={reconstruction?.automatic}
        onRun={reconstruction?.onRun}
        arches={reconstruction?.arches ?? []}
        onFit={onFit}
        onRetry={reconstruction?.onRetry}
        statusMessage={reconstruction?.status ?? null}
      />
    );
  } else {
    toolRail = verifyTools;
  }

  return (
    <CadShell
      experienceMode="doctor"
      className={`is-segment-workspace is-viewport-first is-extreme-simple${planBusy ? " is-plan-preparing" : ""}`}
      inspectorOpen={false}
      header={
        <CadTopBar
          eyebrow="SEGMENT"
          caseName={caseName}
          canUndo={canUndo && !prepLocked}
          canRedo={canRedo && !prepLocked}
          onUndo={onUndo}
          onRedo={onRedo}
          onRequestNewCase={onRequestNewCase}
        />
      }
      toolRail={toolRail}
      viewport={
        <div
          className="cad-seg-viewport-host"
          data-testid="segment-viewport"
          data-segment-step={substep}
        >
          {viewport}
          {!planBusy ? identityPreview : null}
          {activeAutomatedJourney ? <AutomatedCaseJourney {...activeAutomatedJourney} /> : null}
          {!activeAutomatedJourney && prepView ? (
            <AutoScanPreparationOverlay view={prepView} onRetry={scanPreparation?.onRetry} />
          ) : null}
          {segView && !activeAutomatedJourney && !planBusy ? (
            <CadOperationLoader
              view={segView}
              testIdPrefix="seg-run"
              onRetry={segmentation?.onRetry}
            />
          ) : null}
          {reconView && !activeAutomatedJourney && !planBusy ? (
            <CadOperationLoader
              view={reconView}
              testIdPrefix="recon-run"
              onRetry={reconstruction?.onRetry}
            />
          ) : null}
          {planView ? (
            <CadOperationLoader
              view={planView}
              testIdPrefix="plan-prep"
              onRetry={planPreparation?.onRetry}
            />
          ) : null}
          {showBusyLoader ? (
            <div data-testid="segment-processing-overlay">
              <CadOperationLoader
                testIdPrefix="segment-busy"
                view={indeterminateLoader(processingMessage ?? "Please wait", "Working")}
              />
            </div>
          ) : null}
          {substep === "auto-segmentation" && segmentationReviewAlerts.length > 0 ? (
            <div className="cad-segmentation-review-alerts" role="alert" data-testid="segmentation-review-alerts">
              {segmentationReviewAlerts.map((message) => <p key={message}>{message}</p>)}
            </div>
          ) : null}
          {extrudePanel && substep === "edit-scans" ? (
            <div className="cad-extrude-panel-host" data-testid="segment-extrude-panel">
              {extrudePanel}
            </div>
          ) : null}
          {trimPlanePanel && substep === "edit-scans" ? (
            <div className="cad-extrude-panel-host" data-testid="segment-trim-plane-panel-host">
              {trimPlanePanel}
            </div>
          ) : null}
          <div className="cad-seg-arch-toggle" data-testid="segment-arch-toggle">
            {archVisibility && onArchVisibility ? (
              <ArchVisibilitySelector value={archVisibility} onChange={onArchVisibility} />
            ) : (
              <>
                <button
                  type="button"
                  className={`cad-arch-chip ${showUpper ? "is-active" : ""}`}
                  data-testid="tool-upper"
                  onClick={onToggleUpper}
                >
                  Upper
                </button>
                <button
                  type="button"
                  className={`cad-arch-chip ${showLower ? "is-active" : ""}`}
                  data-testid="tool-lower"
                  onClick={onToggleLower}
                >
                  Lower
                </button>
              </>
            )}
          </div>
          {numberingPanel && substep === "verify" ? (
            <div className="cad-tooth-numbering-host" data-testid="segment-tooth-numbering">
              {numberingPanel}
            </div>
          ) : null}
        </div>
      }
      transport={
        <WorkflowTransport
          activeStepId={substep}
          steps={SEGMENT_WORKSPACE_STEPS}
          previousLabel="Previous"
          onPrevious={transportLocked ? undefined : onTransportPrevious}
          nextLabel={nextLabel}
          onNext={transportLocked || prepBlocksNext ? undefined : onTransportNext}
          nextDisabled={nextDisabled || transportLocked || prepBlocksNext}
          hideNext={Boolean(activeAutomatedJourney) || substep === "auto-segmentation"}
          // Earlier steps stay reachable while the current one waits for its Run action.
          onSelectStep={transportLocked ? undefined : onSelectSubstep}
          completedSteps={completedSteps}
          // Automated processing uses the journey for progress while the transport keeps the step rail.
          rebuilding={transportBusy && !activeAutomatedJourney}
          rebuildMessage={processingMessage ?? "Updating the dental model. Please wait."}
        />
      }
    />
  );
}
