import { useEffect, useMemo, useRef, useState } from "react";
import type {
  Case,
  CaseDentalIntelligencePayload,
  DoctorPrescription,
  IntakeArtifact,
  MeshValidationResult,
  PreparationJob,
  SegmentationJob,
} from "@alignerstudio/contracts";
import { createSceneLayerRegistry } from "@alignerstudio/types";
import {
  api,
  type PipelineDiagnostic,
  type ProcessingStatus,
} from "../api/client";
import { buildCaseIntakeReadiness, formatIntakeUploadState } from "../caseIntake";
import { segmentationInputNote } from "../intake/scanQuality";
import { ConfirmDialog } from "../design-system";
import { CadTooltipProvider } from "../design-system/radix";
import { ProfessionalSettingsModal } from "../workspace/ProfessionalSettingsModal";
import { useProfessionalSettingsStore } from "../workspace/professionalSettingsStore";
import { AnalysisPanel } from "../components/AnalysisPanel";
import { CaseIntakeInspector, CaseIntakePanel } from "../components/CaseIntakePanel";
import { ScanViewportBar } from "../components/ScanViewportBar";
import { FoundationPanel } from "../components/FoundationPanel";
import { WorkflowPrerequisitePanel } from "../components/WorkflowPrerequisitePanel";
import type { PreparationPreview, PreparationRequest } from "../components/ScanPreparationForm";
import type { SegmentationReviewRequest } from "../components/SegmentationReviewForm";
import {
  SegmentationInstanceInspector,
  SegmentationReviewActions,
  SegmentationReviewNav,
  SegmentationReviewSummary,
  SegmentationUnavailableState,
} from "../components/SegmentationReviewWorkspace";
import { ToothAnatomySection } from "../components/ToothAnatomySection";
import { buildSegmentationReviewPresentation, segmentationEnvironmentBlocked } from "../viewer/segmentationReviewUx";
import { ProductionPanel } from "../components/ProductionPanel";
import { RefinementPanel } from "../components/RefinementPanel";
import { AppliancesPanel } from "../components/AppliancesPanel";
import { OcclusionPanel } from "../components/OcclusionPanel";
import { StagingFoundation } from "../components/StagingFoundation";
import { StagingPanel } from "../components/StagingPanel";
import { TreatmentSetupFoundation } from "../components/TreatmentSetupFoundation";
import { TreatmentSetupPanel } from "../components/TreatmentSetupPanel";
import { AttachmentEditor } from "../components/AttachmentEditor";
import { VirtualSetupBar } from "../components/VirtualSetupBar";
import { ValidationReportPanel } from "../components/ValidationReportPanel";
import { DoctorRefinementPanel } from "../components/DoctorRefinementPanel";
import { ManufacturingPrepPanel } from "../components/ManufacturingPrepPanel";
import { FinalReviewPanel } from "../components/FinalReviewPanel";
import { ValidationWorkflowPanel } from "../components/ValidationWorkflowPanel";
import { ContextualToothToolbar } from "../components/ContextualToothToolbar";
import { InspectionPanel } from "../components/InspectionPanel";
import { type ArchIsolationMode } from "../components/WorkspaceViewportChrome";
import { ProposalPanels } from "../components/ProposalPanels";
import { StageTimeline } from "../components/StageTimeline";
import { ValidationPanel } from "../components/ValidationPanel";
import {
  cancelFixtureEdits,
  cloneMovement,
  FV05_GEOMETRIC_ENGINE_REQUIRED,
  hasMovementChanges,
} from "../review/editing";
import {
  modifyIPRAmount,
  resetAdjunctProposals,
  setAttachmentStatus,
  setIPRStatus,
} from "../review/proposalEditing";
import type {
  MovementSummary,
  ProposalStatus,
  ReviewBundle,
  ReviewStage,
  ReviewToothMesh,
  TreatmentSetupComparison,
} from "../review/types";
import { StageViewer } from "../viewer/StageViewer";
import { fv04InstancesFromReview } from "../viewer/fv04CadScene";
import {
  armAttachmentPlacement,
  copyAttachment,
  createAttachment,
  emptyAttachmentEditor,
  observeAttachmentSetup,
  pasteAttachment,
  redoAttachment,
  removeAttachment,
  repositionAttachment,
  resizeAttachment,
  rotateAttachment,
  selectAttachment,
  setAttachmentDraft,
  setAttachmentType,
  undoAttachment,
  type AttachmentEditorState,
  type AttachmentType,
  type SurfaceAnchor,
} from "../viewer/fv07Attachment";
import {
  fitAllCommand,
  importedScanIsPrimary,
  isScanWorkspace,
  loadingCoversWorkspace,
  presentScanWorkflow,
  resolveWorkspaceSceneGraph,
  revealImportedScan,
  scanHeaderActionLabel,
  treatmentSetupAllowed,
} from "../viewer/scanWorkspace";
import {
  browserScanViewStore,
  deleteLocalScanViews,
  restoreLocalScanViews,
  saveVerifiedScanView,
  saveVerifiedScanViews,
  sha256Hex,
} from "../viewer/scanViewCache";
import { findToothByKey } from "../viewer/toothKey";
import { useToothSelection } from "../viewer/useToothSelection";
import {
  AdaptiveInspector,
  ContextualWorkspaceToolbar,
  PrimaryStatus,
  SegmentationReviewStrip,
  SmartWidgets,
  WorkflowOrientation,
} from "../components/workspace/ClinicalChrome";
import {
  buildDentalMapEntries,
  buildFeedbackModel,
  buildInspectorModel,
  buildSegmentationReviewModel,
  deleteShortcutEffect,
  isTextEntryTarget,
  matchWorkspaceShortcut,
  toothReviewLabel,
  type CameraCommand,
  type ToothLabelMode,
} from "../interaction/model";
import { DentalMap } from "../workspace/DentalMap";
import { SegmentationReviewDesk } from "../workspace/SegmentationReviewDesk";
import { PostSegmentationDesk } from "../workspace/PostSegmentationDesk";
import { Phase3IdentityPreview } from "../workspace/Phase3IdentityPreview";
import type { SegmentationToolContext } from "../workspace/ContextualSegmentationTools";
import { ToothNumberingPanel } from "../workspace/ToothNumberingPanel";
import { useAutoScanPreparation } from "../workspace/useAutoScanPreparation";
import type { EditScansToolId } from "../workspace/EditScansTools";
import { ExtrudePanel } from "../workspace/ExtrudePanel";
import { mergePipelineDiagnostics } from "../workspace/pipelineMerge";
import {
  useAutoSegmentation,
  type AutoSegEvents,
  type AutoSegOutcome,
} from "../workspace/useAutoSegmentation";
import { useAutoReconstruction } from "../workspace/useAutoReconstruction";
import type { AutomatedJourneyRow } from "../workspace/AutomatedCaseJourney";
import {
  AUTO_RECON_COPY,
  RECON_ARCHES,
  archSummary,
  rebuildRecordProblem,
  shouldAutoAdvanceToScreen3,
  shouldAutoAdvanceToVerify,
  type ReconArch,
  type ReconServerStatus,
} from "../workspace/autoReconstruction";
import { archIdentityDerived, type CaseToothIdentity } from "../workspace/toothIdentity";
import { createAutomaticScreen3Handoff } from "../workspace/screen2FastPath";
import {
  buildVerifyHandoff,
  verifyHandoffProblem,
  type RebuiltScans,
} from "../workspace/verifyHandoff";
import { useVerifyReview } from "../workspace/useVerifyReview";
import {
  canContinueToScreen3,
  verifyLabels,
  type VerifyAcceptedState,
} from "../workspace/verifyReview";
import {
  clearScreen2PreviewOnlyCase,
  readScreen2PreviewOnlyCase,
  setScreen2PreviewOnlyCase,
} from "../workspace/screen2PreviewOnly";
import { VerifyTeethTools } from "../workspace/VerifyTeethTools";
import { memoizeByDeps } from "../workspace/memoizeByDeps";
import type { DentalSceneGraph } from "../viewer/sceneGraph";
import { AUTO_SEG_COPY, segmentationSourceKey } from "../workspace/autoSegmentation";
import type { DoctorViewId } from "../workspace/DoctorViewPad";
import { archSelectionCamera, doctorViewCamera } from "../workspace/doctorViewCamera";
import { archVisibilityFrom, type ArchVisibility } from "../workspace/ArchVisibilitySelector";
import {
  archFailed,
  classifySegmentationRun,
  failClosedDiagnostic,
} from "../workspace/segmentationRunOutcome";
import {
  coerceSegmentStep,
  nextSegmentStep,
  screen2ReopenView,
  completedSegmentSteps,
  usesScanFraming,
  usesSegmentReviewPresentation,
  previousSegmentStep,
  type SegmentWorkspaceStepId,
} from "../workspace/segmentWorkspaceSteps";
import { useDoctorModeStore } from "../workspace/doctorModeStore";
import { ProcessModeSwitch } from "../workspace/ProcessModeSwitch";
import {
  automaticScanPreparationEnabled,
  useProcessModeStore,
} from "../workspace/processModeStore";
import {
  buildPresentationToothLabels,
  doctorModeToothLabel,
} from "../workspace/presentationLayer";
import {
  ApplianceCadDesk,
  ApplianceToolRail,
} from "../workspace/ApplianceCadDesk";
import {
  activeStagingPlan,
  buildToothApplianceCounts,
} from "../workspace/appliancePresentation";
import type { AuxiliaryType } from "../workspace/appliancePresentation";
import { SetupToolPalette } from "../workspace/SetupToolPalette";
import {
  isPrescriptionLockedForTooth,
  useSetupDeskStore,
} from "../workspace/setupDeskStore";
import {
  StagingArchSummary,
  StagingCapabilityNotes,
  StagingMovementLayer,
} from "../workspace/StagingDesk";
import { ToothSetupInspector } from "../workspace/ToothSetupInspector";
import { ValidationReviewDesk } from "../workspace/ValidationReviewDesk";
import {
  resolveFindingToothKey,
  type PresentedFinding,
} from "../workspace/validationPresentation";
import { ProductionDesk } from "../workspace/ProductionDesk";
import type { ProductionItemId } from "../workspace/productionPresentation";
import { ExportDesk } from "../workspace/ExportDesk";
import type {
  ExportAuditSnapshot,
  ExportManifestSnapshot,
} from "../workspace/exportPresentation";
import { FinalReviewDesk } from "../workspace/FinalReviewDesk";
import { CreateCaseScreen } from "../workspace/CreateCaseScreen";
import {
  submitCreateCase,
  type CreateCaseFormInput,
} from "../workspace/createCaseSubmission";
import {
  autoPrepRailComplete,
  preparedShaKey,
  presentAutoScanPreparation,
  shouldAutoAdvanceToSegmentation,
} from "../workspace/autoScanPreparation";
import {
  bothArchesPresent,
  loadCreateCaseScanBuffers,
  SCAN_LOAD_ERROR_MESSAGE,
  SCAN_LOADING_MESSAGE,
  type ScanLoadState,
} from "../workspace/caseScanContinuity";
import {
  basesFromPresentation,
  gingivaFromPresentation,
  mergeReconstructionIntoStage,
  type ReconstructionPhase,
  type ReconstructionPresentationPayload,
} from "../workspace/reconstructionPresentation";
import {
  labeledSourceForViewer,
  showPresentationBaseOnVerify,
} from "../workspace/verifyPresentationBinding";
import {
  DEFAULT_VERIFY_COMPOSITION,
  getVerifyComposition,
} from "../workspace/verifyPresentationComposition";
import {
  applyCervicalPresentation,
  hydrateCervicalPresentation,
  type CervicalPresentationByArch,
} from "../workspace/cervicalPresentation";
import { extractObservedGingivaSurface, maskReviewedSourceInstances } from "../viewer/labeledSourceSurface";
import type {
  GingivaDesignMode,
  GingivaDesignProposalPayload,
  ScanBaseDesignProposalPayload,
  S74ArchPreviewPayload,
} from "../workspace/gingivaDesign";
import {
  archesWithProductBase,
  hydrateVerifyBases,
  type VerifyBaseArch,
  type VerifyBaseBuffers,
} from "../workspace/verifyBaseBinding";
import type { NextAction } from "../interaction/nextAction";
import { dedupeNotice, workflowOrientation } from "../interaction/smartUx";
import { commandIdForShortcut, resolveToolbar, viewportCommandMutatesClinicalState } from "../interaction/toolbar";
import { resolveWidgets } from "../interaction/widgets";
import { claimTerminalLoad } from "../performance/processingLifecycle";
import { nextLabelMode, resolveViewerLabelMode } from "../viewer/presentation/labelPolicy";
import {
  decideGeometricMovement,
  planGroupWorldDelta,
  worldGizmoToMovement,
  type GeometricBounds,
} from "../viewer/fv04CadTransform";
import {
  beginTransformTransaction,
  buildToothInteractionState,
  canTransformTooth,
  normalizeClientEditReason,
  updateTransformTransaction,
  type EditProvenanceReason,
  type InteractionTransaction,
} from "../viewer/toothInteraction";
import { CadToolRail } from "../components/workspace/CadToolRail";
import {
  AppShell,
  BottomTimeline,
  DentalMapSurface,
  RightInspector,
  ViewerOverlay,
  WorkflowHeader,
  WorkspaceContainer,
} from "../components/workspace/WorkspacePrimitives";
import {
  useWorkspaceChromeStore,
  workspaceShellClassNames,
} from "../workspace/workspaceChromeStore";
import {
  resolveWorkflow,
  resolveWorkflowNavigation,
  workflowDoctorLabel,
  workflowLabel,
  workflowStepFromHistory,
  workflowStepIndex,
  type WorkflowStepId,
} from "../workflow";
import { CaseLoadingOverlay, ProductionEmptyState } from "../components/production/ProductionPrimitives";
import { resolveLoadingPresentation } from "../components/production/loadingPresentation";
import {
  readRememberedActiveCaseId,
  readRememberedActiveWorkspace,
  readScanArchMode,
  readScreen2Step,
  rememberActiveCaseId,
  rememberActiveWorkspace,
  rememberScanArchMode,
  rememberScreen2Step,
  resolveRestoredWorkspace,
  shouldAutoOpenRememberedCaseOnStartup,
} from "../caseWorkspacePersistence";
import {
  archUploadsFromCase,
  caseDisplayName,
  segmentationPreparedSha,
  segmentationSourceSha,
} from "../caseWorkspaceHydration";
import { DemoWorkspace } from "../screen3/demo/DemoWorkspace";
import {
  DEMO_WORKSPACE_CASE_ID,
  demoWorkspaceCaseId,
  isDemoWorkspaceHash,
} from "../screen3/demo/demoEntry";
import { Screen3Workspace } from "../screen3/Screen3Workspace";
import { usePlanPreparation } from "../screen3/planPreparation";
import {
  probeFormat2Session,
  reopenableScreen3Workspace,
  shouldMountScreen3,
} from "../screen3/screen3Entry";

type WorkspaceId = WorkflowStepId;

type Arch = "upper" | "lower";
type UploadState = "empty" | "uploading" | "valid" | "invalid" | "error";

interface ArchUpload {
  filename: string;
  size: number;
  state: UploadState;
  validation: MeshValidationResult | null;
  intake?: IntakeArtifact | null;
}

interface EditSnapshot {
  before: ReviewBundle;
  tooth: string;
  beforeMovement: MovementSummary;
  afterMovement: MovementSummary;
  group?: ReadonlyArray<{
    tooth: string;
    beforeMovement: MovementSummary;
    afterMovement: MovementSummary;
  }>;
}

const UNCONFIGURED_BOUNDS: GeometricBounds = {
  maxAbsTranslation: null,
  maxAbsRotationDegrees: null,
  override: false,
};

const EMPTY_UPLOAD: ArchUpload = { filename: "", size: 0, state: "empty", validation: null };

function unavailableReviewBundle(reason: string): ReviewBundle {
  return {
    stages: [],
    provenance: "generated",
    fixture: false,
    realDataAvailable: false,
    unavailableReason: reason,
    proposalKind: "original_generated",
    editHistory: [],
    iprSites: [],
    attachmentSites: [],
  };
}

function pipelineStage(diagnostic: PipelineDiagnostic | null): ReviewStage | null {
  const teeth = (diagnostic?.tooth_instances ?? [])
    .map<ReviewToothMesh>((tooth) => ({
      instanceId: tooth.instance_id,
      archInstanceId: tooth.arch_instance_id ?? null,
      fdiNumber: tooth.fdi_number,
      toothRef: tooth.tooth_ref,
      semanticLabel: tooth.semantic_label,
      planningMode: tooth.planning_mode,
      arch: tooth.arch,
      confidence: tooth.confidence ?? 0,
      vertices: tooth.vertices,
      faces: tooth.faces,
      sourceFaceIndices: tooth.source_face_indices,
      centroid: tooth.centroid,
      landmarks: tooth.landmarks ?? null,
      coordinateSystem: tooth.coordinate_system ?? null,
      movementReferenceFrame: tooth.movement_reference_frame ?? tooth.coordinate_system ?? null,
      anatomyExtent: tooth.anatomy_extent ?? "crown_only_stl",
      identificationStatus: tooth.identification_status,
      movement: {
        translationX: 0,
        translationY: 0,
        translationZ: 0,
        rotation: 0,
        tip: 0,
        torque: 0,
        angulation: 0,
        intrusion: 0,
        extrusion: 0,
      },
      validationStatus:
        tooth.fixture || tooth.provenance === "fixture" || tooth.experimental ? "unavailable" : "pass",
      validationMessage:
        tooth.fixture || tooth.provenance === "fixture" || tooth.experimental
          ? "Fixture/test-only surface. Treatment validation was not run."
          : "Treatment validation was not run on this surface.",
      provenance: tooth.provenance,
      fixture: tooth.fixture,
      experimental: tooth.experimental,
    }));
  if (!diagnostic || teeth.length === 0) return null;
  return {
    index: 0,
    stageId:
      diagnostic.backend === "toothgroupnet"
        ? "toothgroupnet-model-prediction-stage"
        : "toothinstancenet-validation-stage",
    teeth,
    validationStatus:
      diagnostic.backend === "toothgroupnet" || diagnostic.fixture || diagnostic.provenance === "fixture"
        ? "unavailable"
        : diagnostic.duplicate_fdi_numbers?.length || diagnostic.missing_fdi_numbers?.length
          ? "warning"
          : "pass",
    collisionCount: 0,
    proximityCount: 0,
    contactCount: 0,
    warnings: [
      ...(diagnostic.backend === "toothgroupnet"
        ? [
            "ToothGroupNetwork machine prediction. Requires review; not clinically accepted.",
            "TGNet semantic classes are not FDI identities.",
          ]
        : []),
      ...(diagnostic.duplicate_fdi_numbers?.length ? [`Duplicate FDI: ${diagnostic.duplicate_fdi_numbers.join(", ")}`] : []),
      ...(diagnostic.missing_fdi_numbers?.length
        ? [`Identity/data not established (reported FDI gap: ${diagnostic.missing_fdi_numbers.join(", ")})`]
        : []),
      ...(diagnostic.excluded_fragment_count ? [`Excluded zero-face fragments: ${diagnostic.excluded_fragment_count}`] : []),
    ],
    provenance: diagnostic.provenance ?? "experimental",
    fixture: diagnostic.fixture ?? false,
    label: diagnostic.backend === "toothgroupnet" ? "TGNet model prediction · requires review" : undefined,
    metadata:
      diagnostic.backend === "toothgroupnet"
        ? {
            role: "model-prediction",
            segmentation: "toothgroupnet",
            model: diagnostic.model_name ?? "ToothGroupNetwork FinalModel",
            reviewState: "requires_review",
          }
        : undefined,
  };
}

function segmentationRunDetails(diagnostic: PipelineDiagnostic | null): string[] | undefined {
  if (!diagnostic) return undefined;
  const details = (["upper", "lower"] as const).flatMap((arch) => {
    const result =
      diagnostic.segmentation_by_arch?.[arch] ??
      (diagnostic.arch === arch ? diagnostic.segmentation_summary : null);
    if (!result) return [];
    const gingiva =
      diagnostic.gingiva_segmentation_by_arch?.[arch] ??
      (diagnostic.arch === arch ? diagnostic.gingiva_segmentation : null);
    const gingivaDetails = gingiva
      ? [
          `S4 gingiva · label 0 · ${gingiva.quality.gingiva_face_count.toLocaleString()} source faces (${(gingiva.quality.gingiva_coverage_fraction * 100).toFixed(1)}%) · ${gingiva.quality.gingiva_connected_component_count} edge-connected regions`,
          `Tooth–gingiva interface ${gingiva.quality.tooth_gingiva_boundary_edge_count.toLocaleString()} shared edges · ${gingiva.quality.tooth_gingiva_boundary_component_count} boundary components · ${gingiva.quality.gingiva_enclosed_by_single_tooth_candidate_count.toLocaleString()} enclosed-by-tooth review candidates`,
          `Uncertain ${gingiva.quality.uncertain_face_count.toLocaleString()} · unassigned ${gingiva.quality.unassigned_face_count.toLocaleString()} · mapping ${gingiva.source_face_mapping.status} · source topology preserved · experimental, doctor review required`,
        ]
      : [];
    return [
      `${arch.toUpperCase()} · ${result.model_name} · ${result.tooth_instance_count} predicted tooth instances`,
      `${result.tooth_face_count.toLocaleString()} tooth faces · ${result.gingiva_face_count.toLocaleString()} gingiva · ${result.uncertain_face_count.toLocaleString()} uncertain · ${result.unassigned_face_count.toLocaleString()} unassigned`,
      `${result.runtime_seconds.toFixed(1)} s · ${(result.peak_rss_bytes / 1024 ** 3).toFixed(2)} GiB peak memory · source faces ${result.mapped_face_count.toLocaleString()}/${result.source_face_count.toLocaleString()} mapped`,
      `Source ${result.source_mesh_sha256.slice(0, 16)}… · FDI not assigned · machine output requires review`,
      ...gingivaDetails,
    ];
  });
  const failures = diagnostic.failures ?? [];
  if (diagnostic.backend === "toothgroupnet" && failures.length) {
    details.push(...failures);
  } else if (
    details.length === 0 &&
    ["model_unavailable", "segmentation_failed", "blocked_by_environment"].includes(diagnostic.state)
  ) {
    details.push(`Model status: ${diagnostic.state.replaceAll("_", " ")}.`);
    details.push(...failures);
    if (diagnostic.runtime_blocker) details.push(diagnostic.runtime_blocker);
  }
  return details.length ? details : undefined;
}

export function App(): JSX.Element {
  const [demoWorkspace, setDemoWorkspace] = useState(
    () => typeof window !== "undefined" && isDemoWorkspaceHash(window.location.hash),
  );
  const [demoCaseId, setDemoCaseId] = useState(
    () =>
      (typeof window !== "undefined" && demoWorkspaceCaseId(window.location.hash)) ||
      "",
  );
  useEffect(() => {
    const sync = () => {
      const hash = window.location.hash;
      setDemoWorkspace(isDemoWorkspaceHash(hash));
      setDemoCaseId(demoWorkspaceCaseId(hash) ?? "");
    };
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  const [patientReference, setPatientReference] = useState("");
  const [activeCase, setActiveCase] = useState<Case | null>(null);
  const [screen2PreviewOnlyCaseId, setScreen2PreviewOnlyCaseId] = useState<string | null>(() =>
    typeof window === "undefined" ? null : readScreen2PreviewOnlyCase(window.localStorage),
  );
  const [automaticFlowCaseId, setAutomaticFlowCaseId] = useState<string | null>(null);
  const [validation, setValidation] = useState<MeshValidationResult | null>(null);
  const [archUploads, setArchUploads] = useState<Record<Arch, ArchUpload>>({
    upper: EMPTY_UPLOAD,
    lower: EMPTY_UPLOAD,
  });
  const [fileInputKeys, setFileInputKeys] = useState<Record<Arch, number>>({ upper: 0, lower: 0 });
  const [preparationPreview, setPreparationPreview] = useState<{
    arch: Arch;
    body: PreparationPreview;
  } | null>(null);
  const [preparationJob, setPreparationJob] = useState<{ arch: Arch; job: PreparationJob } | null>(
    null,
  );
  const [fv04SelectedInstanceId, setFv04SelectedInstanceId] = useState<string | null>(null);
  const [reviewArch, setReviewArch] = useState<Arch>("upper");
  const fv04Instances = useMemo(() => {
    // Active review arch only — upper/lower instance ids overlap (0..13).
    const source = archUploads[reviewArch].intake?.segmentation?.review?.instances ?? [];
    return fv04InstancesFromReview(source, fv04SelectedInstanceId);
  }, [archUploads, fv04SelectedInstanceId, reviewArch]);
  const [segmentationJob, setSegmentationJob] = useState<{ arch: Arch; job: SegmentationJob } | null>(
    null,
  );
  const [pipelineDiagnostic, setPipelineDiagnostic] = useState<PipelineDiagnostic | null>(null);
  const [segmentationAlerts, setSegmentationAlerts] = useState<{
    caseId: string;
    messages: string[];
    excludedIds: Partial<Record<Arch, number>>;
  } | null>(null);
  useEffect(() => {
    const caseId = activeCase?.id;
    if (!caseId || !pipelineDiagnostic || ![
      "identification_incomplete", "planning_ready",
    ].includes(pipelineDiagnostic.state)) {
      setSegmentationAlerts(null);
      return;
    }
    let cancelled = false;
    void api.getAutomaticReviewDraft(caseId).then((draft) => {
      if (cancelled) return;
      const messages = (draft.review_required ?? []).flatMap((finding) => {
        const arch = finding.arch === "lower" ? "Lower" : "Upper";
        if (finding.code === "tooth_count_exceeds_available_fdi_positions") {
          return [`${arch} arch: ${finding.segmented_instances} tooth segments for ${finding.available_positions} available numbered positions. Review the extra segment before confirming FDI labels.`];
        }
        if (finding.code === "relative_small_instance") {
          return [`${arch} arch: a very small segmented region needs review before it is numbered as a tooth.`];
        }
        return [];
      });
      const excludedIds: Partial<Record<Arch, number>> = {};
      for (const arch of ["upper", "lower"] as const) {
        const match = /:instance:(\d+)$/.exec(draft.excluded_tooth_refs?.[arch] ?? "");
        if (match) {
          excludedIds[arch] = Number(match[1]);
          const absent = draft.absent_fdi?.[arch] ?? [];
          messages.push(`${arch === "lower" ? "Lower" : "Upper"} arch: doctor-confirmed ${16 - absent.length} tooth positions; ${absent.join(" and ")} marked absent. One small distal scan segment is excluded from this derived view.`);
        }
      }
      setSegmentationAlerts({ caseId, messages, excludedIds });
    }).catch(() => {
      if (!cancelled) setSegmentationAlerts(null);
    });
    return () => { cancelled = true; };
  }, [activeCase?.id, pipelineDiagnostic?.state, pipelineDiagnostic?.tooth_instance_count]);
  const [dentalIntelligence, setDentalIntelligence] =
    useState<CaseDentalIntelligencePayload | null>(null);
  const [backendTreatment, setBackendTreatment] = useState(false);
  const [exportMessage, setExportMessage] = useState<string | null>(null);
  const [exportPreparing, setExportPreparing] = useState(false);
  const [lastExportManifest, setLastExportManifest] = useState<ExportManifestSnapshot | null>(null);
  const [lastExportAudit, setLastExportAudit] = useState<ExportAuditSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [busyActivity, setBusyActivity] = useState<string | null>(null);
  const [stageIndex, setStageIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showUpper, setShowUpper] = useState(true);
  const [showLower, setShowLower] = useState(true);
  const [archMode, setArchMode] = useState<ArchIsolationMode>("both");
  const [isolateSelectedTooth, setIsolateSelectedTooth] = useState(false);
  const [labelMode, setLabelMode] = useState<ToothLabelMode>("selected");
  const [hoveredToothKey, setHoveredToothKey] = useState<string | null>(null);
  const [cameraCommand, setCameraCommand] = useState<{ nonce: number; command: CameraCommand } | null>(null);
  const [doctorViewId, setDoctorViewId] = useState<DoctorViewId | null>(null);
  const toolRailMode = useWorkspaceChromeStore((state) => state.toolRailMode);
  const inspectorMode = useWorkspaceChromeStore((state) => state.inspectorMode);
  const timelineMode = useWorkspaceChromeStore((state) => state.timelineMode);
  const toggleToolRail = useWorkspaceChromeStore((state) => state.toggleToolRail);
  const toggleInspector = useWorkspaceChromeStore((state) => state.toggleInspector);
  const preferRailForWorkspace = useWorkspaceChromeStore((state) => state.preferRailForWorkspace);
  const experienceMode = useDoctorModeStore((state) => state.experienceMode);
  const processMode = useProcessModeStore((state) => state.mode);
  const screen2PreviewOnly = Boolean(activeCase?.id && screen2PreviewOnlyCaseId === activeCase.id);
  const toggleExperienceMode = useDoctorModeStore((state) => state.toggleExperienceMode);
  const setupActiveTool = useSetupDeskStore((state) => state.activeTool);
  const setSetupActiveTool = useSetupDeskStore((state) => state.setActiveTool);
  const dentalSurfaceMode = useSetupDeskStore((state) => state.dentalSurfaceMode);
  const setDentalSurfaceMode = useSetupDeskStore((state) => state.setDentalSurfaceMode);
  const setupCoordinateFrame = useSetupDeskStore((state) => state.coordinateFrame);
  const setSetupCoordinateFrame = useSetupDeskStore((state) => state.setCoordinateFrame);
  const crownAxisAvailable = useSetupDeskStore((state) => state.crownAxisAvailable);
  const setCrownAxisAvailable = useSetupDeskStore((state) => state.setCrownAxisAvailable);
  const showGeometricContact = useSetupDeskStore((state) => state.showGeometricContact);
  const setShowGeometricContact = useSetupDeskStore((state) => state.setShowGeometricContact);
  const stagingMode = useSetupDeskStore((state) => state.stagingMode);
  const setStagingMode = useSetupDeskStore((state) => state.setStagingMode);
  const showMovementLayer = useSetupDeskStore((state) => state.showMovementLayer);
  const showArchSummary = useSetupDeskStore((state) => state.showArchSummary);
  const stagingMetric = useSetupDeskStore((state) => state.stagingMetric);
  const setStagingMetric = useSetupDeskStore((state) => state.setStagingMetric);
  const applianceMode = useSetupDeskStore((state) => state.applianceMode);
  const setApplianceMode = useSetupDeskStore((state) => state.setApplianceMode);
  const selectedIprSiteId = useSetupDeskStore((state) => state.selectedIprSiteId);
  const setSelectedIprSiteId = useSetupDeskStore((state) => state.setSelectedIprSiteId);
  const selectedAttachmentDefinitionId = useSetupDeskStore(
    (state) => state.selectedAttachmentDefinitionId,
  );
  const setSelectedAttachmentDefinitionId = useSetupDeskStore(
    (state) => state.setSelectedAttachmentDefinitionId,
  );
  const showAllIpr = useSetupDeskStore((state) => state.showAllIpr);
  const setShowAllIpr = useSetupDeskStore((state) => state.setShowAllIpr);
  const selectedFindingId = useSetupDeskStore((state) => state.selectedFindingId);
  const setSelectedFindingId = useSetupDeskStore((state) => state.setSelectedFindingId);
  const validationSeverityFilter = useSetupDeskStore((state) => state.validationSeverityFilter);
  const setValidationSeverityFilter = useSetupDeskStore(
    (state) => state.setValidationSeverityFilter,
  );
  const selectedProductionItemId = useSetupDeskStore((state) => state.selectedProductionItemId);
  const setSelectedProductionItemId = useSetupDeskStore(
    (state) => state.setSelectedProductionItemId,
  );
  const exportManifestOpen = useSetupDeskStore((state) => state.exportManifestOpen);
  const setExportManifestOpen = useSetupDeskStore((state) => state.setExportManifestOpen);
  const selectedFinalDomain = useSetupDeskStore((state) => state.selectedFinalDomain);
  const setSelectedFinalDomain = useSetupDeskStore((state) => state.setSelectedFinalDomain);
  const [auxiliaryType, setAuxiliaryType] = useState<AuxiliaryType>("button");
  const inspectorMinimized = inspectorMode === "collapsed";
  const [showOriginal, setShowOriginal] = useState(false);
  // Observed-source gingiva from rebuild; synthetic remains available as fallback.
  const [showGingiva, setShowGingiva] = useState(false);
  const [showPresentationBase, setShowPresentationBase] = useState(true);
  const [showCervicalBoundaries, setShowCervicalBoundaries] = useState(false);
  /** Contextual boundary-edit tool mode (presentation). Editing remains unavailable until face map is safe. */
  const [boundaryEditActive, setBoundaryEditActive] = useState(false);
  const [segmentationActiveTool, setSegmentationActiveTool] = useState<
    "select" | "sculpt" | "smooth" | "clean"
  >("select");
  const [segmentationSubstep, setSegmentationSubstep] = useState<SegmentWorkspaceStepId>(
    "edit-scans",
  );
  const [activeEditTool, setActiveEditTool] = useState<EditScansToolId | null>(null);
  const [extrudePanelOpen, setExtrudePanelOpen] = useState(false);
  const [extrudeArch, setExtrudeArch] = useState<"upper" | "lower">("upper");
  /** Case whose remembered Screen 2 step has been applied. Prep must not start before that. */
  const [settledScreen2Case, setSettledScreen2Case] = useState<string | null>(null);
  const appliedScreen2CaseRef = useRef<string | null>(null);
  const reopenStepRef = useRef<SegmentWorkspaceStepId | null>(null);
  const reopenPendingRef = useRef(false);
  const [extrudeLengthMm, setExtrudeLengthMm] = useState(8);
  const [extrudeSessionDirty, setExtrudeSessionDirty] = useState(false);
  const [preparedScanBuffers, setPreparedScanBuffers] = useState<
    Partial<Record<Arch, ArrayBuffer>>
  >({});
  /** R14.3 Product Extrude bases in the tooth (source) frame, for Verify composition B. */
  const viewerSceneGraphMemo = useRef<{ deps: readonly unknown[]; value: DentalSceneGraph | null } | null>(null);
  /** Scan identity the loaded segmentation belongs to; any other key means the result is stale. */
  const [segmentationResultKey, setSegmentationResultKey] = useState<string | null>(null);
  const [verifyBase, setVerifyBase] = useState<{ key: string; buffers: VerifyBaseBuffers }>({
    key: "",
    buffers: {},
  });
  /** Rebuild Scans: per-arch rebuilt scan (served mesh + its gated server record), PRESENTATION_ONLY. */
  const [rebuiltScans, setRebuiltScans] = useState<RebuiltScans>({ key: "", byArch: {} });
  /** Derived tooth identity (FDI resolver) for the loaded segmentation, bound to its scan key. */
  const [toothIdentity, setToothIdentity] = useState<CaseToothIdentity | null>(null);
  /** Arches segmented during the current run, shown before the other arch returns. */
  const [partialSegmentation, setPartialSegmentation] = useState<{
    key: string;
    diagnostics: Partial<Record<Arch, PipelineDiagnostic>>;
  } | null>(null);
  /** Derived cervical-margin presentation teeth (PRESENTATION_ONLY) for Verify composition B. */
  const [verifyCervical, setVerifyCervical] = useState<{
    key: string;
    byArch: CervicalPresentationByArch;
  }>({ key: "", byArch: {} });
  /** Prepare result already auto-advanced to Segmentation (once per result). */
  const prepareAutoAdvancedRef = useRef<string | null>(null);
  const segmentationAutoAdvancedRef = useRef<string | null>(null);
  /** Rebuild result already auto-advanced to Verify Teeth (once per result). */
  const verifyAutoAdvancedRef = useRef<string | null>(null);
  const [scanLoadState, setScanLoadState] = useState<ScanLoadState>("IDLE");
  /** Immutable Create-Case source identity for camera survival across prep remounts. */
  const [scanCameraFrameKey, setScanCameraFrameKey] = useState("default");
  const segmentBrushSize = 4;
  const pendingVerifyAfterRebuildRef = useRef(false);
  /** SEGMENTED review: model prediction vs derived refinement (never called AI prediction). */
  const [segmentationLabelView, setSegmentationLabelView] = useState<"original" | "refined">(
    "refined",
  );
  const [gingivaSurfaceMode, setGingivaSurfaceMode] = useState<GingivaDesignMode>("existing");
  const [gingivaDesignByArch, setGingivaDesignByArch] = useState<
    Partial<Record<Arch, GingivaDesignProposalPayload>>
  >({});
  const [gingivaDesignLoading, setGingivaDesignLoading] = useState(false);
  const [gingivaDesignError, setGingivaDesignError] = useState<string | null>(null);
  const [scanBaseDesignByArch, setScanBaseDesignByArch] = useState<
    Partial<Record<Arch, ScanBaseDesignProposalPayload>>
  >({});
  const [scanBaseDesignLoading, setScanBaseDesignLoading] = useState(false);
  const [scanBaseDesignVisible, setScanBaseDesignVisible] = useState(true);
  const [scanBaseEdgeProfileMm, setScanBaseEdgeProfileMm] = useState(0.8);
  const [scanBaseDesignError, setScanBaseDesignError] = useState<string | null>(null);
  const [reconstructionPhase, setReconstructionPhase] = useState<ReconstructionPhase>("SEGMENTED");
  const [reconstructionBusy, setReconstructionBusy] = useState(false);
  const [reconstructionMessage, setReconstructionMessage] = useState<string | null>(null);
  const [reconstructionPresentation, setReconstructionPresentation] =
    useState<ReconstructionPresentationPayload | null>(null);
  useEffect(() => {
    if (reconstructionPresentation?.patient_gingiva_status === "review") {
      setGingivaSurfaceMode("designed");
    }
  }, [reconstructionPresentation?.patient_gingiva_status]);
  const reconstructionPollRef = useRef<number | null>(null);
  const [showTargetGhost, setShowTargetGhost] = useState(true);
  const [prescriptionOverride, setPrescriptionOverride] = useState(false);
  const [showSegmentation, setShowSegmentation] = useState(true);
  const [showMovementVectors, setShowMovementVectors] = useState(false);
  const [originalScanBuffers, setOriginalScanBuffers] = useState<
    Partial<Record<Arch, ArrayBuffer>>
  >({});
  const [localScanCache, setLocalScanCache] = useState<{ upper: boolean; lower: boolean }>({
    upper: false,
    lower: false,
  });
  const scanRestoreAttempted = useRef<string | null>(null);
  const [originalOpacity, setOriginalOpacity] = useState(0.22);
  const [wireframe, setWireframe] = useState(false);
  const [confirmNewCaseOpen, setConfirmNewCaseOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const professionalSettings = useProfessionalSettingsStore();
  useEffect(() => {
    document.documentElement.dataset.viewerBackground = professionalSettings.background;
  }, [professionalSettings.background]);
  const [hiddenToothIds, setHiddenToothIds] = useState<ReadonlySet<number>>(new Set());
  const [reviewBundle, setReviewBundle] = useState<ReviewBundle>(() =>
    unavailableReviewBundle(
      "Case preparation in progress. Import both arches to begin.",
    ),
  );
  const [draftMovement, setDraftMovement] = useState<MovementSummary | null>(null);
  const [geometricBounds, setGeometricBounds] = useState<GeometricBounds>(UNCONFIGURED_BOUNDS);
  const [recalculationState, setRecalculationState] = useState<
    "idle" | "recalculating" | "complete"
  >("idle");
  const [workspace, setWorkspace] = useState<WorkspaceId>("case-intake");
  const workspaceRef = useRef(workspace);
  workspaceRef.current = workspace;
  const [dependencyNotice, setDependencyNotice] = useState<string | null>(null);
  const ignoreWorkspaceHistory = useRef(false);
  const historyBoot = useRef(true);
  const workspaceHydrated = useRef(false);
  const [gizmoMode, setGizmoMode] = useState<"translate" | "rotate">("translate");

  useEffect(() => {
    if (setupActiveTool === "move") setGizmoMode("translate");
    else if (setupActiveTool === "rotate") setGizmoMode("rotate");
  }, [setupActiveTool]);

  useEffect(() => {
    if (workspace === "treatment-setup") {
      setShowTargetGhost(true);
    }
  }, [workspace]);
  const [attachmentEditor, setAttachmentEditor] = useState<AttachmentEditorState>(() =>
    emptyAttachmentEditor("setup-unbound"),
  );
  const attachmentEditorRef = useRef(attachmentEditor);
  const attachmentPasteRef = useRef(false);
  attachmentEditorRef.current = attachmentEditor;
  const attachmentSetupId = reviewBundle.versionId ?? "setup-unbound";
  useEffect(() => {
    setAttachmentEditor((current) => observeAttachmentSetup(current, attachmentSetupId));
  }, [attachmentSetupId]);
  const [undoStack, setUndoStack] = useState<EditSnapshot[]>([]);
  const [redoStack, setRedoStack] = useState<EditSnapshot[]>([]);
  const [processingStatus, setProcessingStatus] = useState<ProcessingStatus | null>(null);
  const [editReason, setEditReason] = useState<EditProvenanceReason>("doctor_edit");
  const [transformTransaction, setTransformTransaction] = useState<InteractionTransaction | null>(
    null,
  );
  const [versionCompare, setVersionCompare] = useState<TreatmentSetupComparison | null>(null);

  const fixtureStage = reviewBundle.stages[stageIndex] ?? null;
  const treatmentAvailable = reviewBundle.realDataAvailable && fixtureStage !== null;
  const pipelineReviewStage = useMemo(() => pipelineStage(pipelineDiagnostic), [pipelineDiagnostic]);
  const clinicalReviewStage = treatmentAvailable ? fixtureStage : pipelineReviewStage;
  const activeReviewStage = useMemo(() => {
    if (
      reconstructionPhase === "REBUILT" ||
      reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
      reconstructionPhase === "VERIFY"
    ) {
      return mergeReconstructionIntoStage(clinicalReviewStage, reconstructionPresentation);
    }
    // SEGMENTED: optional derived refinement tooth masks (not model prediction overwrite).
    if (
      reconstructionPhase === "SEGMENTED" &&
      segmentationLabelView === "refined" &&
      reconstructionPresentation?.teeth?.length &&
      reconstructionPresentation.truth_state === "OBSERVED_SEGMENTED"
    ) {
      return mergeReconstructionIntoStage(clinicalReviewStage, reconstructionPresentation);
    }
    return clinicalReviewStage;
  }, [
    clinicalReviewStage,
    reconstructionPhase,
    reconstructionPresentation,
    segmentationLabelView,
  ]);
  // Bound to the segmentation result too, so a re-segmented scan never reuses an old collar.
  const verifyCervicalKey = `${activeCase?.id ?? ""}|${clinicalReviewStage?.teeth.length ?? 0}|${segmentationResultKey ?? ""}`;
  const verifyCervicalByArch: CervicalPresentationByArch =
    verifyCervical.key === verifyCervicalKey ? verifyCervical.byArch : {};
  const reconstructionGingiva = useMemo(() => {
    const gingiva = gingivaFromPresentation(reconstructionPresentation);
    if (!gingiva.length) return [];
    if (
      reconstructionPhase === "REBUILT" ||
      reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
      reconstructionPhase === "VERIFY"
    ) {
      return gingiva;
    }
    // SEGMENTED review: show observed source-backed gingiva when available.
    if (
      reconstructionPhase === "SEGMENTED" &&
      (reconstructionPresentation?.truth_state === "OBSERVED_SEGMENTED" ||
        reconstructionPresentation?.designed_gingiva_preview === true)
    ) {
      return gingiva;
    }
    return [];
  }, [reconstructionPhase, reconstructionPresentation]);
  const persistedGingivaDesignProposals = useMemo(() => {
    if (!reconstructionPresentation?.designed_gingiva_preview) return [];
    return reconstructionPresentation.gingiva.flatMap((mesh) => {
      if (mesh.arch !== "upper" && mesh.arch !== "lower") return [];
      const source = reconstructionPresentation.labeled_source?.find((entry) => entry.arch === mesh.arch);
      if (!source?.sourceSha) return [];
      return [{
        schema: "gingiva_design_proposal/v2" as const,
        arch: mesh.arch as "upper" | "lower",
        source_sha256: source.sourceSha,
        geometry_class: "PRESENTATION_ONLY_DESIGNED_GEOMETRY" as const,
        clinical_geometry: false as const,
        requires_review: true as const,
        acceptance_state: "UNVALIDATED_PREVIEW",
        vertices: mesh.vertices,
        faces: mesh.faces,
        face_provenance: mesh.faces.map(() => ({ kind: "designed_surface" as const, source_face_id: -1, synthetic: true })),
        collar_count: 0,
        papilla_count: 0,
        quality: { vertex_count: mesh.vertices.length, face_count: mesh.faces.length, degenerate_face_count: 0, duplicate_face_count: 0, finite: true, valid_indices: true },
        geometry_gates: { available: false, self_collision_pair_count: null, tooth_collision_pair_count: null, cervical_boundary_contact_pair_count: null, checks: "See saved S7.7 diagnostics" },
        artifact_path: "", artifact_sha256: "", mapping_status: "SOURCE_BOUND", self_intersection_check: "UNVALIDATED", tooth_collision_check: "UNVALIDATED", surface_continuity_check: "UNVALIDATED",
      }];
    });
  }, [reconstructionPresentation]);
  const viewerGingivaDesignProposals = useMemo(
    () => persistedGingivaDesignProposals.length
      ? persistedGingivaDesignProposals
      : Object.values(gingivaDesignByArch).filter(
          (design): design is GingivaDesignProposalPayload => Boolean(design),
        ),
    [persistedGingivaDesignProposals, gingivaDesignByArch],
  );
  const viewerScanBaseDesignProposals = useMemo(
    () => scanBaseDesignVisible
      ? Object.values(scanBaseDesignByArch).filter(
          (proposal): proposal is ScanBaseDesignProposalPayload => Boolean(proposal),
        )
      : [],
    [scanBaseDesignByArch, scanBaseDesignVisible],
  );
  const correctedLabeledSource = useMemo(() => maskReviewedSourceInstances(
    labeledSourceForViewer(reconstructionPresentation, reconstructionPhase),
    segmentationAlerts && segmentationAlerts.caseId === activeCase?.id
      ? segmentationAlerts.excludedIds : {},
  ), [reconstructionPresentation, reconstructionPhase, segmentationAlerts, activeCase?.id]);
  const observedGingivaSummary = useMemo(() => {
    const sourceArches = labeledSourceForViewer(reconstructionPresentation, reconstructionPhase);
    if (!sourceArches?.length) return null;
    const surfaces = sourceArches.map((arch) =>
      extractObservedGingivaSurface(arch.vertices, arch.faces, arch.vertexLabels, undefined, {
        labels: arch.faceLabels,
        sourceFaceIndices: arch.sourceFaceIndices,
        observedFaceIndices: arch.observedGingivaFaceIndices,
      }),
    );
    const faceCount = surfaces.reduce((sum, surface) => sum + surface.faceCount, 0);
    const uncertainMargins = surfaces.reduce(
      (sum, surface) =>
        sum +
        surface.excludedMixedLabelFaces +
        surface.excludedUnknownLabelFaces +
        surface.invalidFaces,
      0,
    );
    return `${faceCount.toLocaleString()} observed · ${uncertainMargins.toLocaleString()} uncertain/invalid · papilla gaps held open`;
  }, [reconstructionPhase, reconstructionPresentation]);
  const gingivaDesignSummary = useMemo(() => {
    if (persistedGingivaDesignProposals.length && (gingivaSurfaceMode === "designed" || gingivaSurfaceMode === "combined")) {
      if (reconstructionPresentation?.patient_gingiva_status === "review") {
        return "Patient gingiva for review. Teeth and the 0.85 mm neck are unchanged. Not manufacturing-ready.";
      }
      if (reconstructionPresentation?.patient_gingiva_status === "failed") {
        return "Patient gingiva failed. The previous preview is not shown as a success.";
      }
      return "S7.7 designed gingiva · unvalidated preview · printable STL unchanged";
    }
    if (gingivaDesignLoading) return "Generating a source-bound collar and papilla preview…";
    if (gingivaDesignError) return `Design unavailable · ${gingivaDesignError}`;
    const designs = Object.values(gingivaDesignByArch).filter(
      (design): design is GingivaDesignProposalPayload => Boolean(design),
    );
    if (!designs.length) return observedGingivaSummary;
    const collars = designs.reduce((sum, design) => sum + design.collar_count, 0);
    const papillae = designs.reduce((sum, design) => sum + design.papilla_count, 0);
    const states = new Set(designs.map((design) => design.acceptance_state));
    const selfCollisions = designs.reduce(
      (sum, design) => sum + (design.geometry_gates.self_collision_pair_count ?? 0),
      0,
    );
    const toothCollisions = designs.reduce(
      (sum, design) => sum + (design.geometry_gates.tooth_collision_pair_count ?? 0),
      0,
    );
    const status = states.has("REJECTED_BY_GEOMETRY_GATES")
      ? `rejected · ${selfCollisions} self / ${toothCollisions} tooth intersections`
      : states.has("PROPOSAL_REQUIRES_GEOMETRY_GATES")
        ? "geometry gates pending"
        : "review required";
    return `${collars} collars · ${papillae} papilla proposals · ${status}`;
  }, [gingivaDesignByArch, gingivaDesignError, gingivaDesignLoading, observedGingivaSummary, persistedGingivaDesignProposals, gingivaSurfaceMode, reconstructionPresentation]);
  const scanBaseDesignSummary = useMemo(() => {
    if (scanBaseDesignLoading) return "Generating an independent base component…";
    if (scanBaseDesignError) return `Base preview unavailable · ${scanBaseDesignError}`;
    const proposals = Object.values(scanBaseDesignByArch).filter(
      (proposal): proposal is ScanBaseDesignProposalPayload => Boolean(proposal),
    );
    if (!proposals.length) return null;
    return proposals
      .map((proposal) => {
        const status = proposal.gates_all_pass
          ? `closed standalone · ${proposal.measured_minimum_base_thickness_mm?.toFixed(1) ?? "?"} mm · scan attachment pending`
          : proposal.integrated_with_source_scan
            ? `integrated candidate rejected · ${proposal.integrity.open_edge_count} open edges · ${proposal.self_collision_pair_count ?? "unknown"} self-collisions · clearance checks ${proposal.integrated_geometry_gates.component_clearance_checks.toLowerCase()}`
            : `rejected · ${proposal.integrity.open_edge_count} open edges · ${proposal.self_collision_pair_count ?? "unknown"} self-collisions · ${proposal.integrated_geometry_gates.base_to_tooth_collision_pair_count ?? "unknown"} tooth / ${proposal.integrated_geometry_gates.base_to_gingiva_collision_pair_count ?? "unknown"} gingiva intersections`;
        return `${proposal.arch} ${proposal.integrity.vertex_count.toLocaleString()} vertices / ${proposal.integrity.face_count.toLocaleString()} faces · ${status}`;
      })
      .join(" · ");
  }, [scanBaseDesignByArch, scanBaseDesignError, scanBaseDesignLoading]);
  const reconstructionBases = useMemo(
    () =>
      reconstructionPhase === "REBUILT" ||
      reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
      reconstructionPhase === "VERIFY"
        ? basesFromPresentation(reconstructionPresentation)
        : [],
    [reconstructionPhase, reconstructionPresentation],
  );
  const presentationBaseTechnicalNote = useMemo(() => {
    if (!reconstructionBases.length) return null;
    const parts = reconstructionBases.map((base) => {
      const hash = base.artifactSha256 ? base.artifactSha256.slice(0, 12) : "n/a";
      return `${base.arch}:${base.methodVersion ?? "base"}:${hash}`;
    });
    return `Presentation-only derived geometry · Base ${parts.join(" · ")}`;
  }, [reconstructionBases]);
  const { selection, selectTooth, clearSelection, replaceSelection, multiSelectedKeys, preserveAcrossTeeth } =
    useToothSelection(activeReviewStage?.teeth ?? []);
  const selectedTooth = selection.selectedToothRef;

  useEffect(() => {
    preserveAcrossTeeth(activeReviewStage?.teeth ?? []);
  }, [activeReviewStage, preserveAcrossTeeth]);

  useEffect(() => {
    if (archMode === "both") {
      setShowUpper(true);
      setShowLower(true);
    } else if (archMode === "upper") {
      setShowUpper(true);
      setShowLower(false);
    } else {
      setShowUpper(false);
      setShowLower(true);
    }
  }, [archMode]);

  const activeCaseId = activeCase?.id ?? null;
  useEffect(() => {
    setGingivaDesignByArch({});
    setGingivaDesignError(null);
    setGingivaSurfaceMode("existing");
    setScanBaseDesignByArch({});
    setScanBaseDesignVisible(true);
    setScanBaseDesignError(null);
  }, [activeCaseId, archUploads.upper.intake?.sha256, archUploads.lower.intake?.sha256]);
  useEffect(() => {
    if (!activeCaseId) return;
    setArchMode(readScanArchMode(activeCaseId) ?? "both");
  }, [activeCaseId]);

  useEffect(() => {
    if (!activeCaseId || !isScanWorkspace(workspace)) return;
    rememberScanArchMode(activeCaseId, archMode);
  }, [activeCaseId, workspace, archMode]);

  useEffect(() => {
    if (!activeCaseId || !isScanWorkspace(workspace)) return;
    if (originalScanBuffers.upper || originalScanBuffers.lower) return;
    const upperSha = archUploads.upper.intake?.sha256 ?? "";
    const lowerSha = archUploads.lower.intake?.sha256 ?? "";
    if (!upperSha && !lowerSha) return;
    const attemptKey = `${activeCaseId}:${upperSha}:${lowerSha}`;
    if (scanRestoreAttempted.current === attemptKey) return;
    scanRestoreAttempted.current = attemptKey;
    const scanStore = browserScanViewStore();
    if (!scanStore) return;
    let cancelled = false;
    void (async () => {
      try {
        const cached = await restoreLocalScanViews(scanStore, {
          caseId: activeCaseId,
          arches: [
            { arch: "upper", sha256: upperSha || null },
            { arch: "lower", sha256: lowerSha || null },
          ],
        });
        if (cancelled || (!cached.upper && !cached.lower)) return;
        setOriginalScanBuffers(cached);
        setLocalScanCache({ upper: Boolean(cached.upper), lower: Boolean(cached.lower) });
        if (bothArchesPresent(cached)) {
          setScanLoadState("SCANS_READY");
        }
      } catch {
        // Cache miss stays a truthful unavailable scan state.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [
    activeCaseId,
    workspace,
    archUploads.upper.intake?.sha256,
    archUploads.lower.intake?.sha256,
    originalScanBuffers.upper,
    originalScanBuffers.lower,
  ]);

  const isolatedArch = archMode === "both" ? null : archMode;
  const isolatedToothKey = isolateSelectedTooth ? selectedTooth : null;
  const showImportedScan = revealImportedScan({
    workspace,
    hasScan: Boolean(originalScanBuffers.upper || originalScanBuffers.lower),
  });
  const keepScanContextDuringSegmentation = segmentationSubstep === "auto-segmentation";
  // Screen 2 switches Upper / Both / Lower through StageViewer visibility only, so the arch
  // flags stay constant there and selecting an arch never rebuilds the scene.
  const archLayersStable =
    experienceMode === "doctor" && (workspace === "analysis" || workspace === "case-intake");
  const layerShowUpper = archLayersStable || showUpper;
  const layerShowLower = archLayersStable || showLower;
  const sceneLayers = useMemo(
    () =>
      createSceneLayerRegistry({
        "upper-teeth": { visible: layerShowUpper, available: activeReviewStage !== null },
        "lower-teeth": { visible: layerShowLower, available: activeReviewStage !== null },
        "gingiva-base": {
          // UX-2: presentation gingiva is a doctor toggle — never clinical anatomy.
          visible: showGingiva && activeReviewStage !== null,
          available: activeReviewStage !== null,
          reason: "Presentation gingiva only. Synthetic band is not clinical anatomy.",
        },
        "original-scan": {
          visible: showOriginal || showImportedScan || keepScanContextDuringSegmentation,
          available: Boolean(originalScanBuffers.upper || originalScanBuffers.lower),
        },
        segmentation: { visible: showSegmentation, available: pipelineReviewStage !== null },
        "current-stage": { visible: treatmentAvailable, available: treatmentAvailable },
        "proposed-setup": {
          visible: showTargetGhost && treatmentAvailable,
          available: treatmentAvailable,
          reason: treatmentAvailable
            ? "Target / proposed setup ghost overlay."
            : "Requires a treatment proposal.",
        },
        "tooth-labels": { visible: true, available: activeReviewStage !== null },
        "movement-vectors": {
          visible: showMovementVectors,
          available: treatmentAvailable,
          reason: treatmentAvailable
            ? "Remaining movement from current stage to target."
            : "Requires a treatment proposal.",
        },
      }),
    [
      activeReviewStage,
      originalScanBuffers,
      pipelineReviewStage,
      showGingiva,
      showImportedScan,
      keepScanContextDuringSegmentation,
      layerShowLower,
      showMovementVectors,
      showOriginal,
      showSegmentation,
      showTargetGhost,
      layerShowUpper,
      treatmentAvailable,
    ],
  );
  const targetStage = useMemo(
    () => (treatmentAvailable ? reviewBundle.stages.at(-1) ?? null : null),
    [reviewBundle.stages, treatmentAvailable],
  );
  // Inspector context is not a dependency. Changing it does not rebuild geometry or the BVH.
  const displayScanBuffers = useMemo(
    () => ({
      upper: preparedScanBuffers.upper ?? originalScanBuffers.upper,
      lower: preparedScanBuffers.lower ?? originalScanBuffers.lower,
    }),
    [preparedScanBuffers, originalScanBuffers],
  );
  const sceneGraph = useMemo(
    () =>
      resolveWorkspaceSceneGraph({
        workspace,
        activeReviewStage,
        originalScans: displayScanBuffers,
        layers: sceneLayers,
        realGingiva: reconstructionGingiva.length ? reconstructionGingiva : undefined,
        presentationBases: reconstructionBases.length ? reconstructionBases : undefined,
        // Verify: ivory teeth + pink gingiva. Gray horseshoe scaffold stays off
        // so the doctor view matches ArchForm-class composition (not Extrude scaffold).
        showPresentationBase:
          showPresentationBase &&
          (segmentationSubstep !== "verify" || showPresentationBaseOnVerify()),
      }),
    [
      activeReviewStage,
      displayScanBuffers,
      reconstructionBases,
      reconstructionGingiva,
      sceneLayers,
      showPresentationBase,
      segmentationSubstep,
      workspace,
    ],
  );
  const selectedFixtureTooth = useMemo(
    () => findToothByKey(activeReviewStage?.teeth, selectedTooth),
    [activeReviewStage, selectedTooth],
  );

  const originalTooth =
    selectedTooth === null
      ? null
      : findToothByKey(reviewBundle.stages[0]?.teeth, selectedTooth);
  const currentProposalTooth =
    selectedTooth === null
      ? null
      : findToothByKey(reviewBundle.stages.at(-1)?.teeth, selectedTooth);
  const toothInteractionState = useMemo(() => {
    if (!selectedFixtureTooth || !draftMovement || !currentProposalTooth) return null;
    return buildToothInteractionState({
      caseId: activeCase?.id ?? null,
      tooth: selectedFixtureTooth,
      draft: draftMovement,
      base: currentProposalTooth.movement,
      selected: true,
      transforming: transformTransaction != null,
    });
  }, [
    activeCase?.id,
    currentProposalTooth,
    draftMovement,
    selectedFixtureTooth,
    transformTransaction,
  ]);

  // CROWN_AXIS only when reviewed clinical dental axes exist — never invent.
  useEffect(() => {
    if (!selectedFixtureTooth || !dentalIntelligence) {
      setCrownAxisAvailable(false);
      return;
    }
    const intel = dentalIntelligence.teeth.find(
      (item) =>
        (selectedFixtureTooth.toothRef != null && item.tooth_ref === selectedFixtureTooth.toothRef) ||
        (item.instance_id === selectedFixtureTooth.instanceId &&
          item.arch === selectedFixtureTooth.arch),
    );
    const axesState = intel?.clinical_dental_axes?.state;
    // Only verified reviewed axes unlock CROWN_AXIS — never invent.
    setCrownAxisAvailable(axesState === "verified");
  }, [dentalIntelligence, selectedFixtureTooth, setCrownAxisAvailable]);

  const prescriptionLocks = activeCase?.foundation?.prescription?.locks ?? [];
  const prescriptionLocked =
    Boolean(selectedFixtureTooth) &&
    !prescriptionOverride &&
    isPrescriptionLockedForTooth(prescriptionLocks, {
      toothRef: selectedFixtureTooth?.toothRef,
      fdiNumber: selectedFixtureTooth?.fdiNumber,
      instanceId: selectedFixtureTooth?.instanceId,
      arch: selectedFixtureTooth?.arch,
    });

  const bothArchesValid =
    archUploads.upper.state === "valid" && archUploads.lower.state === "valid";

  // Screen 2 entry: Upper Extrude → Clean, then Lower Extrude → Clean (persisted stage).
  const autoPrepCaseIdRef = useRef<string | null>(null);
  autoPrepCaseIdRef.current = activeCase?.id ?? null;
  const autoPrepSourceShas = useMemo(
    () => ({
      upper: archUploads.upper.intake?.sha256 ?? null,
      lower: archUploads.lower.intake?.sha256 ?? null,
    }),
    [archUploads.upper.intake?.sha256, archUploads.lower.intake?.sha256],
  );
  const autoPrepSourceShasRef = useRef(autoPrepSourceShas);
  autoPrepSourceShasRef.current = autoPrepSourceShas;
  // Prepared result each arch currently displays (or gave up loading); completion waits for it.
  const [autoPrepDisplayedKeys, setAutoPrepDisplayedKeys] = useState<Record<Arch, string | null>>({
    upper: null,
    lower: null,
  });
  const autoPrepOnScreen2 =
    !demoWorkspace &&
    !screen2PreviewOnly &&
    experienceMode === "doctor" &&
    (workspace === "analysis" || workspace === "case-intake") &&
    bothArchesValid &&
    Boolean(activeCase?.id);
  const screen2StepSettled = Boolean(activeCase?.id) && settledScreen2Case === activeCase?.id;
  const autoPrepEnabled = automaticScanPreparationEnabled(
    processMode,
    autoPrepOnScreen2 && segmentationSubstep === "edit-scans" && screen2StepSettled,
  );
  const autoScanPrep = useAutoScanPreparation({
    caseId: activeCase?.id ?? null,
    enabled: autoPrepEnabled,
    observe: autoPrepOnScreen2,
    api,
    refreshKey: (["upper", "lower"] as const)
      .map(
        (arch) =>
          `${archUploads[arch].intake?.sha256 ?? "-"}/${archUploads[arch].intake?.preparation?.active?.output_sha256 ?? "-"}`,
      )
      .join(":"),
    displayedKeys: autoPrepDisplayedKeys,
    currentSourceShas: autoPrepSourceShas,
    // Each arch replaces its displayed scan as soon as its own preparation is committed.
    onArchReady: (arch, status, key) => {
      const caseId = status.case_id;
      if (status.arches[arch]?.origin !== "automatic") return;
      const sourceSha = status.arches[arch]?.source_sha256 ?? null;
      void (async () => {
        try {
          const prepared = await api.downloadActivePreparedMesh(caseId, arch);
          if (autoPrepCaseIdRef.current !== caseId) return;
          if (sourceSha && autoPrepSourceShasRef.current[arch] && autoPrepSourceShasRef.current[arch] !== sourceSha) return;
          setPreparedScanBuffers((current) => ({ ...current, [arch]: prepared }));
        } catch (err) {
          setError(`The prepared scan could not be shown: ${(err as Error).message}`);
        } finally {
          if (autoPrepCaseIdRef.current === caseId) {
            setAutoPrepDisplayedKeys((current) => ({ ...current, [arch]: key }));
          }
        }
      })();
    },
    onReady: (status, key) => {
      const caseId = status.case_id;
      // Manually prepared arches already show their prepared mesh; no camera jump for them.
      if (!(["upper", "lower"] as const).some((arch) => status.arches[arch]?.origin === "automatic")) return;
      void (async () => {
        try {
          const updated = await api.getCase(caseId);
          if (autoPrepCaseIdRef.current !== caseId) return;
          setActiveCase(updated);
          rememberIntake("upper", updated);
          rememberIntake("lower", updated);
          // New frame key → one initial Front refit at the scan presentation scale.
          setDoctorViewId("front");
          setScanCameraFrameKey(`${key}:prepared`);
        } catch (err) {
          setError(`The prepared scans could not be shown: ${(err as Error).message}`);
        }
      })();
    },
  });

  function stopReconstructionPoll(): void {
    if (reconstructionPollRef.current !== null) {
      window.clearInterval(reconstructionPollRef.current);
      reconstructionPollRef.current = null;
    }
  }
  // Refresh reopens the Screen 2 step the doctor was on. A later step is not marked done, and
  // automatic preparation cannot start until this has been applied.
  useEffect(() => {
    if (demoWorkspace || !activeCase?.id) return;
    if (appliedScreen2CaseRef.current !== activeCase.id) {
      appliedScreen2CaseRef.current = activeCase.id;
      const step = screen2ReopenView(readScreen2Step(activeCase.id), {
        prepared: false,
        segmented: false,
        rebuilt: false,
      }).step;
      reopenStepRef.current = step;
      setSettledScreen2Case(activeCase.id);
      if (step !== segmentationSubstep) {
        reopenPendingRef.current = true;
        setSegmentationSubstep(step);
        return;
      }
      reopenPendingRef.current = false;
    }
    // The restore setState has not landed yet. Do not store the step it is replacing.
    if (reopenPendingRef.current && segmentationSubstep !== reopenStepRef.current) return;
    reopenPendingRef.current = false;
    reopenStepRef.current = segmentationSubstep;
    rememberScreen2Step(activeCase.id, segmentationSubstep);
  }, [activeCase?.id, demoWorkspace, segmentationSubstep]);

  const autoPrepAdvanceView = presentAutoScanPreparation({
    status: autoScanPrep.status,
    requestError: autoScanPrep.requestError,
    showCompletion: autoScanPrep.showCompletion,
    currentSourceShas: autoPrepSourceShas,
    awaitingDisplay: autoScanPrep.awaitingDisplay,
  });
  useEffect(() => {
    const key = preparedShaKey(autoScanPrep.status);
    const next = nextSegmentStep("edit-scans");
    if (screen2PreviewOnly || !key || next !== "auto-segmentation") return;
    const advance = shouldAutoAdvanceToSegmentation({
      mode: processMode,
      doctor: experienceMode === "doctor",
      stepSettled: screen2StepSettled,
      step: segmentationSubstep,
      prepareCurrent: autoPrepAdvanceView.complete && !autoPrepAdvanceView.nextDisabled,
      witnessedCompletion: autoScanPrep.showCompletion,
      prepareKey: key,
      alreadyAdvancedKey: prepareAutoAdvancedRef.current,
    });
    if (!advance) return;
    prepareAutoAdvancedRef.current = key;
    setSegmentationSubstep(next);
    setSegmentationActiveTool("select");
    setActiveEditTool(null);
    setExtrudePanelOpen(false);
    setBoundaryEditActive(false);
  }, [
    processMode,
    experienceMode,
    screen2StepSettled,
    segmentationSubstep,
    autoPrepAdvanceView.complete,
    autoPrepAdvanceView.nextDisabled,
    autoScanPrep.showCompletion,
    screen2PreviewOnly,
    autoScanPrep.status,
  ]);

  function resetReconstructionState(): void {
    stopReconstructionPoll();
    setReconstructionPhase("SEGMENTED");
    setReconstructionBusy(false);
    setReconstructionMessage(null);
    setReconstructionPresentation(null);
  }

  async function changeGingivaSurfaceMode(mode: GingivaDesignMode): Promise<void> {
    if (mode === "s7_4") {
      const caseId = activeCase?.id;
      if (!caseId) {
        setGingivaDesignError("Open a segmented case first.");
        return;
      }
      const available = (["upper", "lower"] as const).filter(
        (arch) => Boolean(archUploads[arch].intake?.sha256),
      );
      if (!available.length) {
        setGingivaDesignError("No source-bound arch is available.");
        return;
      }
      setGingivaDesignLoading(true);
      setGingivaDesignError(null);
      try {
        const results = await Promise.all(
          available.map(async (arch) => {
            const preview: S74ArchPreviewPayload = await api.createScreen2ReconstructionPreview(caseId, arch);
            if (preview.source_sha256 !== archUploads[arch].intake?.sha256) {
              throw new Error(`${arch} S7.4 preview no longer matches the source scan.`);
            }
            const base: ScanBaseDesignProposalPayload = {
              schema: "scan_base_design_proposal/v1",
              case_id: caseId,
              arch,
              source_sha256: preview.source_sha256,
              geometry_class: "PRESENTATION_ONLY_DERIVED_GEOMETRY",
              clinical_geometry: false,
              requires_review: true,
              acceptance_state: preview.base.acceptance_state,
              vertices: preview.base.vertices,
              faces: preview.base.faces,
              integrity: preview.base.integrity,
              self_collision_pair_count: preview.base.self_collision_pair_count,
              self_collision_check: preview.base.self_collision_check,
              flat_floor_plane_residual_mm: preview.base.floor_flatness_p95_mm,
              measured_minimum_base_thickness_mm: preview.base.measured_depth_mm,
              minimum_base_thickness_passed: Math.abs(preview.base.measured_depth_mm - 8) <= 0.1,
              export_reload_integrity: preview.base.roundtrip_valid,
              scan_attachment: "standalone S7.5 OpenVDB-remeshed base component",
              scan_integrated_ready: false,
              integrated_with_source_scan: false,
              source_face_ids: [],
              face_provenance_kind: Array(preview.base.faces.length).fill("synthetic_base"),
              source_face_mapping_method: "none; derived component",
              integrated_geometry_gates: {
                source_self_collision_pair_count: null,
                proposal_self_collision_pair_count: preview.base.self_collision_pair_count,
                base_to_tooth_collision_pair_count: preview.assembly
                  .base_to_tooth_intersections as number | null,
                base_to_gingiva_collision_pair_count: preview.assembly
                  .base_to_gingiva_intersections as number | null,
                lineage_ambiguous_face_count: 0,
                component_clearance_checks: preview.assembly.clearance_check as string,
              },
              edge_profile_applied: true,
              unsupported_controls: ["source fusion", "tooth clearance", "gingiva clearance"],
              gates_all_pass: false,
              artifact_path: preview.artifact_path,
              artifact_sha256: preview.artifact_sha256,
            };
            return [arch, preview.gingiva, base] as const;
          }),
        );
        if (activeCase?.id !== caseId) return;
        setGingivaDesignByArch((previous) => ({
          ...previous,
          ...Object.fromEntries(results.map(([arch, gingiva]) => [arch, gingiva])),
        }));
        setScanBaseDesignByArch((previous) => ({
          ...previous,
          ...Object.fromEntries(results.map(([arch, _gingiva, base]) => [arch, base])),
        }));
        setScanBaseDesignVisible(true);
        setGingivaSurfaceMode("s7_4");
      } catch (error) {
        setGingivaDesignError(
          error instanceof Error ? error.message : "S7.4 arch preview generation failed.",
        );
        setGingivaSurfaceMode("existing");
      } finally {
        setGingivaDesignLoading(false);
      }
      return;
    }
    if (mode !== "designed" && mode !== "combined") {
      setGingivaSurfaceMode(mode);
      return;
    }
    const caseId = activeCase?.id;
    if (!caseId) {
      setGingivaDesignError("Open a segmented case first.");
      return;
    }
    const available = (["upper", "lower"] as const).filter(
      (arch) => Boolean(archUploads[arch].intake?.sha256),
    );
    if (!available.length) {
      setGingivaDesignError("No source-bound arch is available.");
      return;
    }
    if (reconstructionPresentation?.designed_gingiva_preview && persistedGingivaDesignProposals.length) {
      setGingivaSurfaceMode(mode);
      setGingivaDesignError(null);
      return;
    }
    setGingivaDesignLoading(true);
    setGingivaDesignError(null);
    try {
      const current = gingivaDesignByArch;
      const results = await Promise.all(
        available.map(async (arch) => {
          const sourceSha = archUploads[arch].intake?.sha256;
          if (current[arch]?.source_sha256 === sourceSha) return [arch, current[arch]!] as const;
          const proposal = await api.createGingivaDesignPreview(caseId, arch);
          if (proposal.source_sha256 !== sourceSha) {
            throw new Error(`${arch} preview no longer matches the current source scan.`);
          }
          return [arch, proposal] as const;
        }),
      );
      if (activeCase?.id !== caseId) return;
      setGingivaDesignByArch((previous) => ({ ...previous, ...Object.fromEntries(results) }));
      setGingivaSurfaceMode(mode);
    } catch (error) {
      setGingivaDesignError(
        error instanceof Error ? error.message : "Gingiva proposal generation failed.",
      );
      setGingivaSurfaceMode("existing");
    } finally {
      setGingivaDesignLoading(false);
    }
  }

  async function generateScanBaseDesignPreview(edgeProfileMm = scanBaseEdgeProfileMm): Promise<void> {
    const caseId = activeCase?.id;
    if (!caseId) {
      setScanBaseDesignError("Open a case with source scans first.");
      return;
    }
    const available = (["upper", "lower"] as const).filter(
      (arch) => Boolean(archUploads[arch].intake?.sha256),
    );
    if (!available.length) {
      setScanBaseDesignError("No source-bound arch is available.");
      return;
    }
    setScanBaseDesignLoading(true);
    setScanBaseDesignError(null);
    try {
      const results = await Promise.all(
        available.map(async (arch) => {
          const proposal = await api.createScanBaseDesignPreview(caseId, arch, {
            base_height_mm: 8,
            contour_offset_mm: 0,
            minimum_base_thickness_mm: 2,
            edge_profile_mm: edgeProfileMm,
            transition_smoothness: 0.5,
            integrate_with_scan: true,
          });
          if (proposal.source_sha256 !== archUploads[arch].intake?.sha256) {
            throw new Error(`${arch} base preview no longer matches the current source scan.`);
          }
          return [arch, proposal] as const;
        }),
      );
      if (activeCase?.id !== caseId) return;
      setScanBaseDesignByArch((previous) => ({ ...previous, ...Object.fromEntries(results) }));
      setScanBaseDesignVisible(true);
    } catch (error) {
      setScanBaseDesignError(
        error instanceof Error ? error.message : "Base preview generation failed.",
      );
    } finally {
      setScanBaseDesignLoading(false);
    }
  }

  async function applyReconstructionPresentation(
    presentation: ReconstructionPresentationPayload | null,
    phase: ReconstructionPhase = "REBUILT",
  ): Promise<void> {
    let next = presentation;
    // Belt-and-suspenders: Verify/REBUILT never keep labeled-scan binding when
    // per-tooth presentation meshes are present.
    if (
      next &&
      (phase === "REBUILT" || phase === "REBUILT_WITHOUT_BASE" || phase === "VERIFY") &&
      (next.teeth?.length ?? 0) > 0
    ) {
      next = {
        ...next,
        labeled_source: [],
        segmentation_surface_mode: "PRESENTATION_REBUILT",
        truth_state: next.truth_state === "SEGMENTED" ? "PRESENTATION_ONLY" : next.truth_state,
      };
    }
    const hasTeeth = Boolean(next?.teeth?.length);
    const hasGingiva = Boolean(next?.gingiva?.length);
    const hasLabeledSource =
      next?.segmentation_surface_mode === "ORIGINAL_SOURCE_LABELED" &&
      Boolean(next?.labeled_source?.length);
    if (!hasTeeth && !hasGingiva && !hasLabeledSource) return;
    setReconstructionPresentation(next);
    setReconstructionPhase(phase);
    setReconstructionBusy(false);
    setReconstructionMessage(
      next?.designed_gingiva_preview
        ? "Designed gingiva preview · source teeth unchanged · printable export not validated"
        : null,
    );
    setShowGingiva(true);
    setShowPresentationBase(phase !== "SEGMENTED" && !hasLabeledSource);
    if (
      pendingVerifyAfterRebuildRef.current &&
      (phase === "REBUILT" || phase === "REBUILT_WITHOUT_BASE" || phase === "VERIFY")
    ) {
      pendingVerifyAfterRebuildRef.current = false;
      setReconstructionPhase("VERIFY");
      setSegmentationSubstep("verify");
      setSegmentationActiveTool("select");
      setBoundaryEditActive(false);
    }
  }

  async function hydrateReconstructionForCase(
    caseId: string,
    prefetched?: Awaited<ReturnType<typeof api.getReconstructionPresentation>> | null,
  ): Promise<void> {
    try {
      const payload = prefetched === undefined
        ? await api.getReconstructionPresentation(caseId)
        : prefetched;
      if (!payload) throw new Error("No saved reconstruction presentation.");
      const presentation = payload.presentation;
      const hasLabeledSource =
        presentation?.segmentation_surface_mode === "ORIGINAL_SOURCE_LABELED" &&
        Boolean(presentation?.labeled_source?.length);
      if (presentation?.teeth?.length || presentation?.gingiva?.length || hasLabeledSource) {
        const observed =
          presentation.truth_state === "OBSERVED_SEGMENTED" ||
          presentation.phase === "SEGMENTED" ||
          hasLabeledSource;
        await applyReconstructionPresentation(
          presentation,
          observed ? "SEGMENTED" : "REBUILT",
        );
        return;
      }
      if (payload.active_job?.state === "processing") {
        setReconstructionPhase("REBUILDING");
        setReconstructionBusy(true);
        setReconstructionMessage(
          typeof payload.active_job.message === "string"
            ? payload.active_job.message
            : "Reconstructing teeth and gums…",
        );
        const jobId = String(payload.active_job.job_id ?? "");
        if (jobId) pollReconstructionJob(caseId, jobId);
      }
    } catch {
      // No presentation yet — remain SEGMENTED.
      resetReconstructionState();
    }
  }

  function pollReconstructionJob(caseId: string, jobId: string): void {
    stopReconstructionPoll();
    const tick = () => {
      void (async () => {
        try {
          const job = await api.getReconstructionJob(caseId, jobId);
          if (job.state === "processing") {
            setReconstructionPhase("REBUILDING");
            setReconstructionBusy(true);
            setReconstructionMessage(job.message ?? "Reconstructing teeth and gums…");
            return;
          }
          stopReconstructionPoll();
          if (job.state === "completed") {
            const payload = await api.getReconstructionPresentation(caseId);
            await applyReconstructionPresentation(payload.presentation, "REBUILT");
            return;
          }
          setReconstructionPhase("FAILED");
          setReconstructionBusy(false);
          pendingVerifyAfterRebuildRef.current = false;
          setReconstructionMessage(
            job.error?.message ?? job.message ?? "Reconstruction could not complete.",
          );
          if (processMode === "automatic" && activeCase) {
            window.setTimeout(() => void openAutomaticTreatmentWorkspace(), 0);
          }
        } catch (err) {
          stopReconstructionPoll();
          setReconstructionPhase("FAILED");
          setReconstructionBusy(false);
          pendingVerifyAfterRebuildRef.current = false;
          setReconstructionMessage((err as Error).message);
          if (processMode === "automatic" && activeCase) {
            window.setTimeout(() => void openAutomaticTreatmentWorkspace(), 0);
          }
        }
      })();
    };
    tick();
    reconstructionPollRef.current = window.setInterval(tick, 750);
  }

  async function handleReconstructionRebuild(): Promise<void> {
    if (!activeCase || reconstructionBusy || reconstructionPhase === "REBUILDING") return;
    setError(null);
    setReconstructionBusy(true);
    setReconstructionPhase("REBUILDING");
    setReconstructionMessage("Reconstructing teeth and gums…");
    try {
      const submitted = await api.submitReconstructionJob(activeCase.id);
      pollReconstructionJob(activeCase.id, submitted.job_id);
    } catch (err) {
      setReconstructionPhase("FAILED");
      setReconstructionBusy(false);
      pendingVerifyAfterRebuildRef.current = false;
      setReconstructionMessage((err as Error).message);
      if (processMode === "automatic" && activeCase) {
        window.setTimeout(() => void openAutomaticTreatmentWorkspace(), 0);
      }
    }
  }

  function handleEnterReconstructionVerify(): void {
    if (
      reconstructionPhase !== "REBUILT" &&
      reconstructionPhase !== "REBUILT_WITHOUT_BASE" &&
      reconstructionPhase !== "VERIFY"
    ) {
      return;
    }
    setReconstructionPhase("VERIFY");
  }

  function clearRealCaseReview(reason: string, options?: { keepScans?: boolean }): void {
    setReviewBundle(unavailableReviewBundle(reason));
    setStageIndex(0);
    clearSelection();
    setHiddenToothIds(new Set());
    if (!options?.keepScans) {
      setOriginalScanBuffers({});
      setPreparedScanBuffers({});
      setLocalScanCache({ upper: false, lower: false });
      setArchMode("both");
    }
    setDraftMovement(null);
    setRecalculationState("idle");
    setExportMessage(null);
    setExportPreparing(false);
    setLastExportManifest(null);
    setLastExportAudit(null);
    setProcessingStatus(null);
    setBusyActivity(null);
    setIsBusy(false);
    // WP-04: dispose interaction/undo state on case change — prevent stale transforms.
    setUndoStack([]);
    setRedoStack([]);
    setTransformTransaction(null);
    setEditReason("doctor_edit");
    setIsolateSelectedTooth(false);
    setVersionCompare(null);
    resetReconstructionState();
  }

  function startBusy(activity: string): void {
    setIsBusy(true);
    setBusyActivity(activity);
  }

  function stopBusy(): void {
    setIsBusy(false);
    setBusyActivity(null);
  }

  const loadingPresentation = useMemo(
    () =>
      resolveLoadingPresentation({
        processingStatus,
        isBusy,
        busyActivity,
        recalculationState,
      }),
    [busyActivity, isBusy, processingStatus, recalculationState],
  );

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setStageIndex((current) => {
        if (current >= reviewBundle.stages.length - 1) {
          setIsPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 900);
    return () => window.clearInterval(timer);
  }, [isPlaying, reviewBundle.stages.length]);

  useEffect(() => {
    // Persist only when a case is active. Clearing on null would wipe the
    // remembered id before the mount-time rehydrate effect can read it.
    if (activeCase?.id) {
      rememberActiveCaseId(activeCase.id);
    }
  }, [activeCase?.id]);

  useEffect(() => {
    // Doctor Mode entry is always Create Case.
    // Persisted case ids stay in sessionStorage for a future explicit Open Case flow,
    // but must never auto-hydrate and bypass Screen 1.
    workspaceHydrated.current = true;
  }, []);

  useEffect(() => {
    preferRailForWorkspace(workspace);
  }, [preferRailForWorkspace, workspace]);

  useEffect(() => () => stopReconstructionPoll(), []);

  // Verify composition B/C: hydrate the R14.3 Product Extrude base in the tooth (source)
  // frame from the persisted chain, so reload and same-session Extrude behave identically.
  const verifyBaseEligible = archesWithProductBase({
    upper: archUploads.upper.intake?.preparation,
    lower: archUploads.lower.intake?.preparation,
  });
  const verifyBaseEligibleKey = verifyBaseEligible.join(",");
  const verifyBaseVersionKey = (["upper", "lower"] as const)
    .map((arch) => archUploads[arch].intake?.preparation?.active?.output_sha256 ?? "-")
    .join(":");
  // Buffers are only valid for the case + preparation version they were fetched for.
  const verifyBaseKey = `${activeCase?.id ?? ""}|${verifyBaseVersionKey}`;
  const verifyBaseBuffers: VerifyBaseBuffers = verifyBase.key === verifyBaseKey ? verifyBase.buffers : {};
  const verifyBaseLoadedKey = `${verifyBaseBuffers.upper ? "u" : ""}${verifyBaseBuffers.lower ? "l" : ""}`;
  useEffect(() => {
    // Segmentation / Rebuild Scans reuse the same R14.3 bases as scan context. They are read on
    // entering Segmentation, so each arch can show its teeth the moment it is segmented.
    if (demoWorkspace) return;
    const contextual =
      segmentationSubstep === "reconstruction" || segmentationSubstep === "auto-segmentation";
    if ((segmentationSubstep !== "verify" && !contextual) || !activeCase?.id) return;
    if (!getVerifyComposition(DEFAULT_VERIFY_COMPOSITION).showPreparedPresentationBase) return;
    const requestKey = verifyBaseKey;
    let cancelled = false;
    void hydrateVerifyBases({
      api,
      caseId: activeCase.id,
      eligible: verifyBaseEligibleKey ? (verifyBaseEligibleKey.split(",") as VerifyBaseArch[]) : [],
      have: verifyBaseBuffers,
    }).then((loaded) => {
      if (cancelled || (!loaded.upper && !loaded.lower)) return;
      setVerifyBase((current) => ({
        key: requestKey,
        buffers: { ...(current.key === requestKey ? current.buffers : {}), ...loaded },
      }));
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segmentationSubstep, activeCase?.id, demoWorkspace, verifyBaseEligibleKey, verifyBaseKey, verifyBaseLoadedKey, pipelineReviewStage]);

  // Screen 2 segmentation: Run Auto Segmentation segments both arches, then derives tooth identity;
  // the result survives refresh via the persisted run record and never needs doctor markers.
  const segmentationKey = segmentationSourceKey({
    caseId: activeCase?.id,
    upper: archUploads.upper.intake
      ? {
          sha256: archUploads.upper.intake.sha256,
          preparedSha256: archUploads.upper.intake.preparation?.active?.output_sha256 ?? null,
        }
      : null,
    lower: archUploads.lower.intake
      ? {
          sha256: archUploads.lower.intake.sha256,
          preparedSha256: archUploads.lower.intake.preparation?.active?.output_sha256 ?? null,
        }
      : null,
  });
  const segmentationKeyRef = useRef<string | null>(segmentationKey);
  segmentationKeyRef.current = segmentationKey;
  const segmentationIsCurrent =
    Boolean(pipelineReviewStage?.teeth?.length) &&
    segmentationResultKey !== null &&
    segmentationResultKey === segmentationKey;
  // Segmentation is complete only with tooth identity derived for both arches of this result.
  const toothIdentityCurrent =
    Boolean(segmentationKey) &&
    toothIdentity?.key === segmentationKey &&
    archIdentityDerived(toothIdentity.byArch.upper, "upper") &&
    archIdentityDerived(toothIdentity.byArch.lower, "lower");
  const segmentationComplete = segmentationIsCurrent && toothIdentityCurrent;
  // The review model is "shown" once its scan context has loaded, so it appears once, complete.
  const segmentationContextShown =
    verifyBaseEligible.length === 0 ||
    verifyBaseEligible.every((arch) => Boolean(verifyBaseBuffers[arch]));
  const autoSegmentation = useAutoSegmentation({
    active:
      !demoWorkspace &&
      experienceMode === "doctor" &&
      (workspace === "analysis" || workspace === "case-intake") &&
      segmentationSubstep === "auto-segmentation" &&
      bothArchesValid,
    sourceKey: segmentationKey,
    hasCurrentResult: segmentationComplete,
    displayed: segmentationContextShown,
    automatic:
      !screen2PreviewOnly &&
      processMode === "automatic" &&
      screen2StepSettled &&
      segmentationSubstep === "auto-segmentation",
    restore: (key, events) => restorePersistedSegmentation(key, events),
    segment: (key, events, arches) => runAutomaticSegmentation(key, events, arches),
  });
  const autoSegPhase = autoSegmentation.view.phase;

  const rebuildKey =
    segmentationComplete && toothIdentity
      ? `${segmentationKey}|${toothIdentity.byArch.upper.artifact_sha256}|${toothIdentity.byArch.lower.artifact_sha256}`
      : null;
  const rebuiltByArch: RebuiltScans["byArch"] =
    rebuildKey && rebuiltScans.key === rebuildKey ? rebuiltScans.byArch : {};
  const rebuiltShownKey = RECON_ARCHES.filter((arch) => rebuiltByArch[arch]).join(",");
  // Rebuild Scans: a rebuilt arch shows its refined cervical transitions; an arch not rebuilt yet
  // keeps the segmentation view (real segmented teeth, unchanged).
  const rebuildReviewStage = useMemo(() => {
    const shown = rebuiltShownKey ? (rebuiltShownKey.split(",") as ReconArch[]) : [];
    const byArch: CervicalPresentationByArch = {};
    for (const arch of shown) {
      if (verifyCervicalByArch[arch]) byArch[arch] = verifyCervicalByArch[arch];
    }
    return shown.length ? applyCervicalPresentation(clinicalReviewStage, byArch) : clinicalReviewStage;
  }, [clinicalReviewStage, verifyCervicalByArch, rebuiltShownKey]);
  // Segmentation in progress: arches already segmented, before the other arch returns.
  const partialSegmentationStage = useMemo(() => {
    if (!partialSegmentation || partialSegmentation.key !== segmentationKey) return null;
    const { upper, lower } = partialSegmentation.diagnostics;
    return pipelineStage(upper && lower ? mergePipelineDiagnostics(upper, lower) : upper ?? lower ?? null);
  }, [partialSegmentation, segmentationKey]);
  const showRebuiltArch = async (arch: ReconArch, status: ReconServerStatus): Promise<true | string> => {
    const caseId = activeCase?.id;
    const key = rebuildKey;
    if (!caseId || !key || !toothIdentity) return "identity_not_current";
    const mesh = await api.downloadRebuiltScan(caseId, arch);
    const problem = rebuildRecordProblem({
      arch,
      status,
      identityArtifactSha256: toothIdentity.byArch[arch]?.artifact_sha256 ?? null,
      meshSha256: mesh?.sha256 ?? null,
    });
    if (problem || !mesh) return problem ?? "rebuild_binding_mismatch";
    // The rebuild derived (and cached) this arch's cervical transitions, so this read is cheap.
    const cervical = await hydrateCervicalPresentation({ api, caseId, arches: [arch] });
    const cervicalKey = verifyCervicalKey;
    setVerifyCervical((current) => ({
      key: cervicalKey,
      byArch: { ...(current.key === cervicalKey ? current.byArch : {}), ...cervical },
    }));
    setRebuiltScans((current) => ({
      key,
      byArch: {
        ...(current.key === key ? current.byArch : {}),
        [arch]: { buffer: mesh.buffer, sha256: mesh.sha256, status },
      },
    }));
    return true;
  };
  const autoReconstruction = useAutoReconstruction({
    active:
      !demoWorkspace &&
      experienceMode === "doctor" &&
      (workspace === "analysis" || workspace === "case-intake") &&
      segmentationComplete,
    sourceKey: rebuildKey,
    start: (arch, force) =>
      activeCase?.id
        ? api.startAutomaticReconstruction(activeCase.id, arch, force)
        : Promise.reject(new Error("No active case")),
    poll: (arch) =>
      activeCase?.id
        ? api.getAutomaticReconstruction(activeCase.id, arch)
        : Promise.reject(new Error("No active case")),
    show: showRebuiltArch,
    automatic:
      !screen2PreviewOnly &&
      processMode === "automatic" &&
      screen2StepSettled &&
      segmentationSubstep === "reconstruction",
  });
  // Verify handoff: every deterministic gate over the current segmentation, identity and rebuilt
  // scans. Next → Verify stays closed (and Verify closes) while any gate fails.
  const segmentedTeethByArch = {
    upper: pipelineReviewStage?.teeth.filter((tooth) => tooth.arch === "upper").length ?? 0,
    lower: pipelineReviewStage?.teeth.filter((tooth) => tooth.arch === "lower").length ?? 0,
  };
  const verifyHandoffInput = {
    segmentationKey,
    segmentationCurrent: segmentationComplete,
    segmentedTeeth: segmentedTeethByArch,
    identity: toothIdentity,
    rebuildKey,
    rebuilt: rebuildKey && rebuiltScans.key === rebuildKey ? rebuiltScans : null,
  };
  const verifyGateProblem = verifyHandoffProblem(verifyHandoffInput);
  const rebuildComplete = autoReconstruction.view.canContinue && verifyGateProblem === null;
  const verifyHandoff = useMemo(
    () => (rebuildComplete ? buildVerifyHandoff(verifyHandoffInput) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rebuildComplete, rebuiltScans, toothIdentity, rebuildKey],
  );
  useEffect(() => {
    // Inputs changed under Rebuild or Verify (re-upload, re-segmentation, new identity): never
    // stay on a stale derivative. A refresh keeps the restored step until its reads finish.
    if (demoWorkspace || screen2PreviewOnly || experienceMode !== "doctor") return;
    if (segmentationSubstep !== "verify" && segmentationSubstep !== "reconstruction") return;
    if (segmentationSubstep === "reconstruction" && segmentationComplete) return;
    if (segmentationSubstep === "verify" && rebuildComplete) return;
    const segPhase = autoSegmentation.state.phase;
    const segmentationKnown =
      Boolean(segmentationResultKey) ||
      Boolean(toothIdentity) ||
      (autoSegmentation.state.key !== null &&
        (segPhase === "idle" || segPhase === "failed" || segPhase === "ready"));
    if (!segmentationKnown) return;
    if (!segmentationComplete) {
      setSegmentationSubstep("auto-segmentation");
      return;
    }
    if (segmentationSubstep !== "verify") return;
    const reconPhase = autoReconstruction.view.phase;
    const reconKnown =
      !rebuildKey ||
      (autoReconstruction.state.key === rebuildKey &&
        reconPhase !== "checking" &&
        reconPhase !== "running");
    if (!reconKnown) return;
    setSegmentationSubstep("reconstruction");
  }, [
    segmentationSubstep,
    experienceMode,
    rebuildComplete,
    segmentationComplete,
    segmentationResultKey,
    toothIdentity,
    autoSegmentation.state.phase,
    autoSegmentation.state.key,
    autoReconstruction.state.key,
    autoReconstruction.view.phase,
    rebuildKey,
    demoWorkspace,
    screen2PreviewOnly,
  ]);

  useEffect(() => {
    if (demoWorkspace || screen2PreviewOnly) return;
    const next = nextSegmentStep("reconstruction");
    if (!rebuildKey || next !== "verify") return;
    const advance = shouldAutoAdvanceToVerify({
      mode: processMode,
      doctor: experienceMode === "doctor",
      step: segmentationSubstep,
      rebuildKey,
      rebuildCurrent: rebuildComplete,
      rebuildPhase: autoReconstruction.view.phase,
      restored: autoReconstruction.state.restored,
      alreadyAdvancedKey: verifyAutoAdvancedRef.current,
    });
    if (!advance) return;
    verifyAutoAdvancedRef.current = rebuildKey;
    // Same entry as Next: Verify opens with no tooth selected.
    handleClearSelection();
    setSegmentationSubstep(next);
    setSegmentationActiveTool("select");
    setActiveEditTool(null);
    setExtrudePanelOpen(false);
    setBoundaryEditActive(false);
    // handleClearSelection is recreated each render and only clears selection.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    processMode,
    experienceMode,
    segmentationSubstep,
    rebuildKey,
    rebuildComplete,
    autoReconstruction.view.phase,
    autoReconstruction.state.restored,
    demoWorkspace,
    screen2PreviewOnly,
  ]);
  const verifyReview = useVerifyReview({
    api,
    caseId: activeCase?.id ?? null,
    active:
      experienceMode === "doctor" &&
      (workspace === "analysis" || workspace === "case-intake") &&
      !demoWorkspace &&
      verifyHandoff !== null,
    handoff: verifyHandoff,
  });
  const verifyReviewState = verifyReview.review;
  const verifyLabelMap = useMemo(
    () => verifyLabels(verifyReviewState, segmentationSubstep === "verify"),
    [verifyReviewState, segmentationSubstep],
  );
  const verifyLabelText = useMemo(
    () => new Map([...verifyLabelMap].map(([key, label]) => [key, label.text])),
    [verifyLabelMap],
  );
  const verifyLabelStates = useMemo(
    () => new Map([...verifyLabelMap].map(([key, label]) => [key, label.state as string])),
    [verifyLabelMap],
  );
  // Screen 2 → Screen 3: the accepted review, held only while it is the current case's review.
  const [screen2Accepted, setScreen2Accepted] = useState<VerifyAcceptedState | null>(null);
  const [automaticScreen3Handoff, setAutomaticScreen3Handoff] = useState<{
    caseId: string;
    sourceKey: string;
  } | null>(null);
  const automaticPlanningHandoffCurrent = Boolean(
    automaticScreen3Handoff?.caseId === activeCase?.id &&
    automaticScreen3Handoff?.sourceKey === segmentationKey,
  );
  // Verify Teeth → Generate treatment plan (session + Stage 0 + teeth/gingiva warm-up).
  const planPreparation = usePlanPreparation();
  async function openAutomaticTreatmentWorkspace(): Promise<void> {
    if (!activeCase?.id) return;
    if (processMode === "automatic" && !rebuildComplete) return;
    const review = verifyReviewState ?? null;
    if (!review?.review_sha256) return;
    handleClearSelection();
    const accepted = canContinueToScreen3(review)
      ? await verifyReview.acceptedState()
      : null;
    if (accepted) setScreen2Accepted(accepted);
    const prepared = await planPreparation.start({
      caseId: activeCase.id,
      reviewSha256: review.review_sha256,
      handoffMode: accepted ? undefined : "automatic_review",
    });
    if (prepared.status === "failed" || prepared.status === "cancelled") return;
    planPreparation.reset();
    setDependencyNotice(null);
    setWorkspace("treatment-setup");
  }
  const resetPlanPreparation = planPreparation.reset;
  const automaticTreatmentOpenedRef = useRef<string | null>(null);
  useEffect(() => resetPlanPreparation(), [activeCase?.id, resetPlanPreparation]);
  async function openAutomaticDraftTreatmentWorkspace(caseId: string, sourceKey: string): Promise<void> {
    if (activeCaseIdRef.current !== caseId || segmentationKeyRef.current !== sourceKey) return;
    setError(null);
    handleClearSelection();
    // Create Stage 0 and prepare both revision-bound arch contexts while still on Screen 2.
    // Screen 3 then reads the ready artifacts instead of starting geometry work in the background.
    const prepared = await planPreparation.start({ caseId, handoffMode: "automatic_review" });
    if (activeCaseIdRef.current !== caseId || segmentationKeyRef.current !== sourceKey) return;
    if (prepared.status === "legacy") {
      planPreparation.fail("legacy_session_present");
      return;
    }
    if (prepared.status !== "ready") return;
    const handoff = createAutomaticScreen3Handoff({
      caseId,
      sourceKey,
      isCurrent: () =>
        activeCaseIdRef.current === caseId && segmentationKeyRef.current === sourceKey,
    });
    if (!handoff) return;
    setAutomaticScreen3Handoff(handoff);
    planPreparation.reset();
    setDependencyNotice(null);
    setScreen2Accepted(null);
    setWorkspace("treatment-setup");
  }
  useEffect(() => {
    if (demoWorkspace || screen2PreviewOnly || !screen2StepSettled) return;
    if (!activeCase?.id || !segmentationKey) return;
    if (!shouldAutoAdvanceToScreen3({
      mode: processMode,
      doctor: experienceMode === "doctor",
      step: segmentationSubstep,
      segmentationKey,
      segmentationCurrent: segmentationComplete,
      segmentationPhase: autoSegPhase,
      alreadyAdvancedKey: segmentationAutoAdvancedRef.current,
    })) return;
    segmentationAutoAdvancedRef.current = segmentationKey;
    void openAutomaticDraftTreatmentWorkspace(activeCase.id, segmentationKey);
  }, [processMode, experienceMode, activeCase?.id, segmentationSubstep,
    segmentationKey, segmentationComplete, autoSegPhase, screen2StepSettled,
    demoWorkspace, screen2PreviewOnly, planPreparation.reset]);
  useEffect(() => {
    if (
      processMode !== "automatic" ||
      !activeCase?.id ||
      (segmentationSubstep !== "reconstruction" && segmentationSubstep !== "verify") ||
      !segmentationComplete ||
      !verifyReviewState?.review_sha256 ||
      !rebuildComplete
    ) return;
    const key = `${activeCase.id}|${verifyReviewState.review_sha256}`;
    if (automaticTreatmentOpenedRef.current === key) return;
    automaticTreatmentOpenedRef.current = key;
    void openAutomaticTreatmentWorkspace();
  }, [
    processMode,
    activeCase?.id,
    segmentationSubstep,
    segmentationComplete,
    rebuildComplete,
    reconstructionPhase,
    verifyReviewState?.review_sha256,
  ]);
  const screen2AcceptedCurrent =
    screen2Accepted !== null &&
    screen2Accepted.case_id === activeCase?.id &&
    (verifyReviewState === null || verifyReviewState.review_sha256 === screen2Accepted.review_sha256);
  // Screen 3 (format 2): the case whose format-2 session the server holds (reopen / created).
  const [format2CaseId, setFormat2CaseId] = useState<string | null>(null);
  const activeCaseIdRef = useRef<string | null>(null);
  activeCaseIdRef.current = activeCase?.id ?? null;

  // Cervical presentation on Verify entry (Rebuild Scans loads it per arch as each arch is shown).
  useEffect(() => {
    if (demoWorkspace || segmentationSubstep !== "verify" || !activeCase?.id) return;
    if (!getVerifyComposition(DEFAULT_VERIFY_COMPOSITION).useClinicalSegmentedTeeth) return;
    if (!clinicalReviewStage?.teeth.length || verifyCervical.key === verifyCervicalKey) return;
    let cancelled = false;
    void hydrateCervicalPresentation({
      api,
      caseId: activeCase.id,
      arches: ["upper", "lower"],
    }).then((byArch) => {
      if (cancelled) return;
      setVerifyCervical({ key: verifyCervicalKey, byArch });
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segmentationSubstep, activeCase?.id, verifyCervicalKey, verifyBaseVersionKey]);

  useEffect(() => {
    if (!workspaceHydrated.current) return;
    if (activeCase?.id) {
      rememberActiveWorkspace(workspace);
    }
  }, [activeCase?.id, workspace]);

  useEffect(() => {
    const onPop = (event: PopStateEvent) => {
      const step = workflowStepFromHistory(event.state);
      if (!step) return;
      ignoreWorkspaceHistory.current = true;
      setDependencyNotice(null);
      setWorkspace(step);
    };
    window.addEventListener("popstate", onPop);
    if (!workflowStepFromHistory(window.history.state)) {
      window.history.replaceState({ workflowStep: workspace }, "");
    }
    return () => window.removeEventListener("popstate", onPop);
  }, [workspace]);

  useEffect(() => {
    if (ignoreWorkspaceHistory.current) {
      ignoreWorkspaceHistory.current = false;
      historyBoot.current = false;
      return;
    }
    const current = workflowStepFromHistory(window.history.state);
    if (current === workspace) {
      historyBoot.current = false;
      return;
    }
    // The first paint is Create Case / case intake. Do not cover a reloaded step with that default.
    if (historyBoot.current && current && workspace === "case-intake") {
      historyBoot.current = false;
      return;
    }
    historyBoot.current = false;
    window.history.pushState({ workflowStep: workspace }, "");
  }, [workspace]);

  useEffect(() => {
    if (demoWorkspace) return;
    if (!shouldAutoOpenRememberedCaseOnStartup()) {
      return;
    }
    // Reserved for an explicit future Open Case path. Startup must not enter here.
    let cancelled = false;
    const rememberedId = readRememberedActiveCaseId();
    if (!rememberedId) return;
    const rememberedWorkspace =
      readRememberedActiveWorkspace() ?? workflowStepFromHistory(window.history.state);
    void (async () => {
      try {
        const restored = await api.getCase(rememberedId);
        if (cancelled) return;
        setActiveCase(restored);
        setPatientReference(restored.patient_reference ?? "");
        const uploads = archUploadsFromCase(restored) as Record<Arch, ArchUpload>;
        setArchUploads(uploads);
        const scanStore = browserScanViewStore();
        if (scanStore) {
          try {
            const cached = await restoreLocalScanViews(scanStore, {
              caseId: rememberedId,
              arches: (["upper", "lower"] as const).map((arch) => ({
                arch,
                sha256: uploads[arch].intake?.sha256,
              })),
            });
            if (!cancelled && (cached.upper || cached.lower)) {
              setOriginalScanBuffers(cached);
              setLocalScanCache({ upper: Boolean(cached.upper), lower: Boolean(cached.lower) });
            }
          } catch {
            // A failed local cache never replaces the case record.
          }
        }
        let processingCompleted = false;
        try {
          const status = await api.getProcessingStatus(rememberedId);
          if (!cancelled && status) {
            setProcessingStatus(status);
            processingCompleted = status.stage_status === "COMPLETED";
          }
        } catch {
          // No processing status yet.
        }
        try {
          const bundle = await api.getTreatment(rememberedId);
          if (cancelled) return;
          setReviewBundle(bundle);
          setBackendTreatment(true);
          workspaceHydrated.current = true;
          setWorkspace(
            resolveRestoredWorkspace({
              remembered: rememberedWorkspace,
              hasTreatment: true,
              hasProcessingCompleted: processingCompleted,
            }),
          );
        } catch {
          if (!cancelled) {
            workspaceHydrated.current = true;
            setWorkspace(
              resolveRestoredWorkspace({
                remembered: rememberedWorkspace,
                hasTreatment: false,
                hasProcessingCompleted: processingCompleted,
              }),
            );
          }
        }
      } catch {
        workspaceHydrated.current = true;
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [demoWorkspace]);

  // Refresh at Screen 3 reopens only a format-2 session held by the server (blueprint §9.11);
  // the legacy remembered-case policy above is unchanged.
  useEffect(() => {
    if (demoWorkspace) return;
    const rememberedId = readRememberedActiveCaseId();
    const rememberedWorkspace = reopenableScreen3Workspace(readRememberedActiveWorkspace());
    if (!rememberedId || !rememberedWorkspace) return;
    let cancelled = false;
    void (async () => {
      const session = await probeFormat2Session(rememberedId);
      if (cancelled || !session || activeCaseIdRef.current) return;
      try {
        const restored = await api.getCase(rememberedId);
        if (cancelled || activeCaseIdRef.current) return;
        setActiveCase(restored);
        setPatientReference(restored.patient_reference ?? "");
        setFormat2CaseId(rememberedId);
        setWorkspace(rememberedWorkspace);
      } catch {
        // The case record is unavailable: stay at Create Case.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [demoWorkspace]);

  const processingMounted = useRef(true);
  const completionLoadJob = useRef<string | null>(null);
  useEffect(() => {
    processingMounted.current = true;
    return () => {
      processingMounted.current = false;
    };
  }, []);

  useEffect(() => {
    const isProcessing = processingStatus?.stage_status === "PROCESSING";
    if (demoWorkspace || !activeCase || !isProcessing) return;
    const caseId = activeCase.id;
    const activeJobId = processingStatus?.job_id ?? null;
    if (completionLoadJob.current && activeJobId && completionLoadJob.current !== activeJobId) {
      completionLoadJob.current = null;
    }
    let cancelled = false;
    const timer = window.setInterval(() => {
      void api.getProcessingStatus(caseId).then((status) => {
        if (cancelled) return;
        setProcessingStatus(status);
        if (status.stage_status === "COMPLETED") {
          if (!claimTerminalLoad(completionLoadJob, status.job_id)) return;
          setBusyActivity("Loading segmentation");
          void Promise.all([
            api.getTreatment(caseId),
            api.getDentalIntelligence(caseId).catch(() => null),
            hydrateReconstructionForCase(caseId),
          ]).then(([bundle, intelligence]) => {
            if (!processingMounted.current) return;
            setReviewBundle(bundle);
            if (intelligence) setDentalIntelligence(intelligence);
            setBackendTreatment(true);
            setStageIndex(0);
            // UX-2R: land on SEGMENTATION desk with canonical presentation — not Setup.
            if (workspaceRef.current === "analysis" || workspaceRef.current === "case-intake") {
              setWorkspace("analysis");
              setSegmentationSubstep("auto-segmentation");
            }
            stopBusy();
          }).catch((error: Error) => {
            if (!processingMounted.current) return;
            setError(error.message);
            stopBusy();
          });
        } else if (
          status.stage_status === "FAILED" ||
          status.stage_status === "CANCELLED" ||
          status.stage_status === "STALE" ||
          status.stage_status === "INTERRUPTED"
        ) {
          stopBusy();
        }
      }).catch((error: Error) => {
        if (cancelled) return;
        setError(error.message);
        stopBusy();
      });
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- poll effect; hydrate on COMPLETED only
  }, [activeCase, demoWorkspace, processingStatus?.stage_status, processingStatus?.job_id]);

  function handleSelectTooth(toothNumber: string, options?: { additive?: boolean }): void {
    selectTooth(toothNumber, options);
    const tooth =
      findToothByKey(reviewBundle.stages.at(-1)?.teeth, toothNumber) ??
      findToothByKey(activeReviewStage?.teeth, toothNumber);
    setDraftMovement(tooth ? cloneMovement(tooth.movement) : null);
    setTransformTransaction(null);
    setEditReason("doctor_edit");
  }

  function handleRegionSelect(keys: readonly string[]): void {
    replaceSelection(keys);
    const primary = keys[0];
    if (!primary) {
      setDraftMovement(null);
      setTransformTransaction(null);
      setEditReason("doctor_edit");
      return;
    }
    const tooth =
      findToothByKey(reviewBundle.stages.at(-1)?.teeth, primary) ??
      findToothByKey(activeReviewStage?.teeth, primary);
    setDraftMovement(tooth ? cloneMovement(tooth.movement) : null);
    setTransformTransaction(null);
    setEditReason("doctor_edit");
  }

  function handleClearSelection(): void {
    clearSelection();
    setDraftMovement(null);
    setTransformTransaction(null);
    setEditReason("doctor_edit");
  }

  function handleAttachmentPlace(anchor: SurfaceAnchor | null): void {
    setAttachmentEditor((current) => {
      if (attachmentPasteRef.current) {
        attachmentPasteRef.current = false;
        return pasteAttachment(current, anchor);
      }
      return createAttachment(current, anchor);
    });
  }

  function handleAttachmentReposition(lineageId: string, anchor: SurfaceAnchor | null): boolean {
    const next = repositionAttachment(attachmentEditorRef.current, lineageId, anchor);
    setAttachmentEditor(next);
    return next.lastRefusal == null;
  }

  function handleAttachmentRotate(lineageId: string, yawRadians: number, tiltRadians: number): boolean {
    const next = rotateAttachment(attachmentEditorRef.current, lineageId, yawRadians, tiltRadians);
    setAttachmentEditor(next);
    return next.lastRefusal == null;
  }

  function handleGizmoMovement(movement: MovementSummary): void {
    if (!draftMovement || !canTransformTooth(draftMovement)) return;
    const frame = selectedFixtureTooth?.coordinateSystem ?? selectedFixtureTooth?.movementReferenceFrame;
    const reported = worldGizmoToMovement({
      worldTranslation: [movement.translationX, movement.translationY, movement.translationZ],
      worldYawDegrees: movement.rotation,
      draft: draftMovement,
      frame: frame ?? null,
      clinicalFrameValidated: false,
    });
    const decision = decideGeometricMovement(reported.movement, geometricBounds);
    if (!decision.accepted) {
      setError(decision.reason);
      return;
    }
    if (decision.override) setError(decision.reason);
    const next = reported.movement;
    setEditReason("gizmo_edit");
    setTransformTransaction((current) => {
      if (!selectedTooth) return current;
      if (!current || current.toothKey !== selectedTooth) {
        return updateTransformTransaction(
          beginTransformTransaction(selectedTooth, draftMovement, "gizmo_edit"),
          next,
        );
      }
      return updateTransformTransaction(current, next);
    });
    setDraftMovement(next);
  }

  function handleDraftChange(movement: MovementSummary): void {
    if (!draftMovement) {
      setDraftMovement(movement);
      setEditReason("numeric_edit");
      return;
    }
    const lockedOrExcluded = Boolean(draftMovement.locked || draftMovement.excluded);
    if (lockedOrExcluded && !canTransformTooth(movement)) {
      // Only lock/exclude flag changes are allowed while blocked.
      const flagsOnly =
        !hasMovementChanges(
          { ...draftMovement, locked: false, excluded: false },
          { ...movement, locked: false, excluded: false },
        );
      if (!flagsOnly) return;
    }
    const decision = decideGeometricMovement(movement, geometricBounds);
    if (!decision.accepted) {
      setError(decision.reason);
      return;
    }
    if (decision.override) setError(decision.reason);
    setEditReason("numeric_edit");
    setDraftMovement(movement);
  }

  async function handleApplyEdit(): Promise<void> {
    if (selectedTooth === null || !draftMovement) return;
    if (prescriptionLocked) {
      setError("Prescription lock active — override required before movement commit.");
      return;
    }
    const beforeMovement = currentProposalTooth?.movement ?? draftMovement;
    if (
      !canTransformTooth(beforeMovement) &&
      hasMovementChanges(
        { ...beforeMovement, locked: false, excluded: false },
        { ...draftMovement, locked: false, excluded: false },
      )
    ) {
      setError(
        beforeMovement.locked
          ? `Tooth ${selectedTooth} is locked; unlock before changing movement`
          : `Tooth ${selectedTooth} is excluded; include before changing movement`,
      );
      return;
    }
    const reason = normalizeClientEditReason(editReason);
    const snapshot: EditSnapshot = {
      before: reviewBundle,
      tooth: selectedTooth,
      beforeMovement: cloneMovement(beforeMovement),
      afterMovement: cloneMovement(draftMovement),
    };
    if (backendTreatment && activeCase) {
      startBusy("Applying tooth edit");
      setRecalculationState("recalculating");
      try {
        // API apply_edit runs Target → Staging → Validation before returning.
        setReviewBundle(
          await api.applyTreatmentEdit(
            activeCase.id,
            selectedTooth,
            draftMovement,
            reason,
            geometricBounds,
          ),
        );
        setUndoStack((current) => [...current, snapshot]);
        setRedoStack([]);
        setTransformTransaction(null);
        setEditReason("doctor_edit");
        setRecalculationState("complete");
        setStageIndex(0);
      } catch (err) {
        setError((err as Error).message);
        setRecalculationState("idle");
      } finally {
        stopBusy();
      }
      return;
    }
    setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
    setRecalculationState("idle");
  }

  async function handleApplyGroup(): Promise<void> {
    if (selectedTooth === null || !draftMovement || !currentProposalTooth) return;
    const stageTeeth = reviewBundle.stages.at(-1)?.teeth ?? [];
    const keys = [
      selectedTooth,
      ...multiSelectedKeys.filter((key) => key !== selectedTooth),
    ];
    const before = currentProposalTooth.movement;
    const members = keys.map((key) => {
      const tooth = stageTeeth.find((item) => toothReviewLabel(item).toothRef === key);
      const movement = key === selectedTooth ? before : (tooth?.movement ?? before);
      return {
        toothKey: key,
        movement,
        hasSurface: Boolean(tooth && tooth.vertices.length > 0),
        presentationOnly: false,
      };
    });
    const plan = planGroupWorldDelta(
      members,
      {
        translationX: draftMovement.translationX - before.translationX,
        translationY: draftMovement.translationY - before.translationY,
        translationZ: draftMovement.translationZ - before.translationZ,
        rotation: draftMovement.rotation - before.rotation,
      },
      geometricBounds,
    );
    if (plan.edits.length === 0) {
      setError(
        plan.refused.map((item) => `${item.toothKey}: ${item.reason}`).join(" ") ||
          "No eligible tooth in the group.",
      );
      return;
    }
    if (plan.refused.length > 0) {
      setError(plan.refused.map((item) => `${item.toothKey}: ${item.reason}`).join(" "));
    }
    const snapshot: EditSnapshot = {
      before: reviewBundle,
      tooth: selectedTooth,
      beforeMovement: cloneMovement(before),
      afterMovement: cloneMovement(draftMovement),
      group: plan.edits.map((edit) => ({
        tooth: edit.toothKey,
        beforeMovement: cloneMovement(
          members.find((member) => member.toothKey === edit.toothKey)?.movement ?? before,
        ),
        afterMovement: cloneMovement(edit.movement),
      })),
    };
    if (backendTreatment && activeCase) {
      startBusy("Applying group edit");
      setRecalculationState("recalculating");
      try {
        setReviewBundle(
          await api.applyTreatmentEditsBatch(
            activeCase.id,
            plan.edits.map((edit) => ({ toothNumber: edit.toothKey, movement: edit.movement })),
            "gizmo_edit",
            geometricBounds,
          ),
        );
        setUndoStack((current) => [...current, snapshot]);
        setRedoStack([]);
        setTransformTransaction(null);
        setEditReason("doctor_edit");
        setRecalculationState("complete");
      } catch (err) {
        setError((err as Error).message);
        setRecalculationState("idle");
      } finally {
        stopBusy();
      }
      return;
    }
    setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
    setRecalculationState("idle");
  }

  async function handleResetTooth(): Promise<void> {
    if (selectedTooth === null) return;
    if (backendTreatment && activeCase) {
      startBusy("Resetting tooth");
      setRecalculationState("recalculating");
      try {
        setReviewBundle(await api.resetTreatmentTooth(activeCase.id, selectedTooth));
        setRecalculationState("complete");
        setStageIndex(0);
      } catch (err) {
        setError((err as Error).message);
        setRecalculationState("idle");
      } finally {
        stopBusy();
      }
      return;
    }
    setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
    setRecalculationState("idle");
  }

  async function handleResetAll(): Promise<void> {
    if (backendTreatment && activeCase) {
      startBusy("Resetting all edits");
      setRecalculationState("recalculating");
      try {
        setReviewBundle(await api.resetAllTreatmentEdits(activeCase.id));
        setRecalculationState("complete");
        setStageIndex(0);
      } catch (err) {
        setError((err as Error).message);
        setRecalculationState("idle");
      } finally {
        stopBusy();
      }
      return;
    }
    setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
    setRecalculationState("idle");
  }

  async function handleUndo(): Promise<void> {
    const snapshot = undoStack.at(-1);
    if (!snapshot) return;
    if (!(backendTreatment && activeCase)) {
      setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
      return;
    }
    setUndoStack((current) => current.slice(0, -1));
    setRedoStack((current) => [...current, snapshot]);
    setRecalculationState("recalculating");
    setReviewBundle(
      snapshot.group && snapshot.group.length > 0
        ? await api.applyTreatmentEditsBatch(
            activeCase.id,
            snapshot.group.map((item) => ({
              toothNumber: item.tooth,
              movement: item.beforeMovement,
            })),
            "system_restore",
          )
        : await api.applyTreatmentEdit(
            activeCase.id,
            snapshot.tooth,
            snapshot.beforeMovement,
            "system_restore",
          ),
    );
    setRecalculationState("complete");
    setDraftMovement(cloneMovement(snapshot.beforeMovement));
    setEditReason("system_restore");
  }

  async function handleRedo(): Promise<void> {
    const snapshot = redoStack.at(-1);
    if (!snapshot) return;
    if (!(backendTreatment && activeCase)) {
      setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
      return;
    }
    setRedoStack((current) => current.slice(0, -1));
    setUndoStack((current) => [...current, snapshot]);
    setRecalculationState("recalculating");
    setReviewBundle(
      snapshot.group && snapshot.group.length > 0
        ? await api.applyTreatmentEditsBatch(
            activeCase.id,
            snapshot.group.map((item) => ({
              toothNumber: item.tooth,
              movement: item.afterMovement,
            })),
            "system_restore",
          )
        : await api.applyTreatmentEdit(
            activeCase.id,
            snapshot.tooth,
            snapshot.afterMovement,
            "system_restore",
          ),
    );
    setRecalculationState("complete");
    setDraftMovement(cloneMovement(snapshot.afterMovement));
    setEditReason("system_restore");
  }

  function handleCancelEdit(): void {
    setReviewBundle((current) => cancelFixtureEdits(current));
    setDraftMovement(currentProposalTooth ? cloneMovement(currentProposalTooth.movement) : null);
  }

  async function handleRecalculate(): Promise<void> {
    if (backendTreatment && activeCase) {
      setRecalculationState("recalculating");
      try {
        setReviewBundle(await api.recalculateTreatment(activeCase.id));
        setStageIndex(0);
        setRecalculationState("complete");
      } catch (err) {
        setError((err as Error).message);
        setRecalculationState("idle");
      }
      return;
    }
    setError(FV05_GEOMETRIC_ENGINE_REQUIRED);
    setRecalculationState("idle");
  }

  async function handleRegenerateStaging(): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Staging regenerate requires an active treatment session.");
      return;
    }
    setRecalculationState("recalculating");
    try {
      setReviewBundle(
        await api.regenerateStaging(activeCase.id, "Doctor-requested staging regenerate", "doctor"),
      );
      setStageIndex(0);
      setRecalculationState("complete");
    } catch (err) {
      setError((err as Error).message);
      setRecalculationState("idle");
    }
  }

  async function handleSaveStagingVersion(): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Saving a staging version requires an active treatment session.");
      return;
    }
    startBusy("Saving staging version");
    try {
      setReviewBundle(
        await api.saveStagingVersion(activeCase.id, "Doctor-saved staging version", "doctor"),
      );
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleRestoreStagingVersion(stagingVersionId: string): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Restoring a staging version requires an active treatment session.");
      return;
    }
    startBusy("Restoring staging version");
    try {
      setReviewBundle(await api.restoreStagingVersion(activeCase.id, stagingVersionId));
      setStageIndex(0);
      setIsPlaying(false);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleExportRequest(): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setExportMessage(
        "Export Package requires an active treatment session. Local demo data cannot be exported.",
      );
      return;
    }
    setExportMessage(null);
    setExportPreparing(true);
    try {
      const download = await api.exportTreatment(activeCase.id);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(download.blob);
      link.download = download.filename;
      link.click();
      URL.revokeObjectURL(link.href);
      const manifest = (download.manifest ?? null) as ExportManifestSnapshot | null;
      setLastExportManifest(manifest);
      setLastExportAudit(null);
      setExportMessage(
        manifest?.manifest_hash
          ? "Export complete. Package ready for re-open and verification."
          : "Export complete. Package metadata unavailable.",
      );
    } catch (err) {
      setExportMessage((err as Error).message);
    } finally {
      setExportPreparing(false);
    }
  }

  async function handleExportReopen(): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setExportMessage("Re-open requires an active treatment session export.");
      return;
    }
    setExportMessage(null);
    setExportPreparing(true);
    try {
      const audit = (await api.reopenExport(activeCase.id)) as ExportAuditSnapshot;
      setLastExportAudit(audit);
      setExportMessage(
        audit.verified
          ? "Re-open complete. Round-trip verification passed."
          : "Re-open complete. Round-trip verification failed — blocked.",
      );
    } catch (err) {
      setExportMessage((err as Error).message);
    } finally {
      setExportPreparing(false);
    }
  }

  async function handleExportReverify(): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setExportMessage("Verification requires an active treatment session export.");
      return;
    }
    setExportMessage(null);
    setExportPreparing(true);
    try {
      // ZIP audit_verify path (existing). Also refresh manufacturing reverify when available.
      const audit = (await api.verifyExport(activeCase.id)) as ExportAuditSnapshot;
      setLastExportAudit(audit);
      if (activeCase.manufacturing_document?.active_export_id) {
        // Existing manufacturing reverify path; ZIP audit remains the desk gate.
        await handleManufacturing({
          action: "reverify",
          actor_role: "doctor",
          arch: reviewArch,
          stage_index: stageIndex,
        });
      }
      setExportMessage(
        audit.verified
          ? "Verification passed. Exported case survived the round trip."
          : "Verification failed. Exported artifacts were not repaired.",
      );
    } catch (err) {
      setExportMessage((err as Error).message);
    } finally {
      setExportPreparing(false);
    }
  }

  async function handleIPRStatus(siteId: string, status: ProposalStatus): Promise<void> {
    if (backendTreatment && activeCase) {
      try {
        setReviewBundle(await api.setIPRStatus(activeCase.id, siteId, status));
      } catch (err) {
        setError((err as Error).message);
      }
      return;
    }
    setReviewBundle((current) => setIPRStatus(current, siteId, status));
  }

  async function handleCommitAttachmentPlacement(): Promise<void> {
    if (!activeCase) return;
    const selected =
      attachmentEditor.records.find((item) => item.lineageId === attachmentEditor.selectedLineageId) ??
      null;
    if (!selected) {
      setError("Preview an attachment on a crown surface before commit.");
      return;
    }
    const plan = activeStagingPlan(activeCase.staging_documents?.[reviewArch] ?? null);
    if (!plan?.staging_id) {
      setError("Attachment placement unavailable — no active staging plan.");
      return;
    }
    const stageCount = plan.stage_count ?? reviewBundle.stages.length;
    const placement = Math.max(0, Math.min(stageIndex, Math.max(stageCount - 2, 0)));
    const removal = Math.max(placement + 1, Math.min(stageCount, stageIndex + 1 || stageCount));
    try {
      await handleStaging({
        action: "place_attachment",
        staging_id: plan.staging_id,
        definition_id: selectedAttachmentDefinitionId ?? selected.attachmentType,
        instance_id: selected.toothInstanceId,
        placement_stage: placement,
        removal_stage: removal,
        translation: [...selected.position],
        rotation: [...selected.orientation],
        actor_role: "doctor",
      });
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleIPRAmount(siteId: string, amount: number): Promise<void> {
    if (backendTreatment && activeCase) {
      try {
        setReviewBundle(await api.modifyIPRAmount(activeCase.id, siteId, amount));
      } catch (err) {
        setError((err as Error).message);
      }
      return;
    }
    setReviewBundle((current) => modifyIPRAmount(current, siteId, amount));
  }

  async function handleAttachmentStatus(siteId: string, status: ProposalStatus): Promise<void> {
    if (backendTreatment && activeCase) {
      try {
        setReviewBundle(await api.setAttachmentStatus(activeCase.id, siteId, status));
      } catch (err) {
        setError((err as Error).message);
      }
      return;
    }
    setReviewBundle((current) => setAttachmentStatus(current, siteId, status));
  }

  async function handleResetProposals(): Promise<void> {
    if (backendTreatment && activeCase) {
      try {
        setReviewBundle(await api.resetTreatmentProposals(activeCase.id));
      } catch (err) {
        setError((err as Error).message);
      }
      return;
    }
    setReviewBundle((current) => resetAdjunctProposals(current));
  }

  async function handleSelectSetupAlternative(alternativeId: string): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Setup alternatives require an active treatment session.");
      return;
    }
    try {
      setReviewBundle(await api.selectSetupAlternative(activeCase.id, alternativeId));
      setStageIndex(0);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleSaveSetupVersion(description: string): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Saving a setup version requires an active treatment session.");
      return;
    }
    startBusy("Saving treatment setup version");
    try {
      setReviewBundle(await api.saveTreatmentVersion(activeCase.id, description, "doctor"));
      setVersionCompare(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleRestoreSetupVersion(versionId: string): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Restoring a setup version requires an active treatment session.");
      return;
    }
    startBusy("Restoring treatment setup version");
    try {
      setReviewBundle(await api.restoreTreatmentVersion(activeCase.id, versionId));
      setStageIndex(0);
      setDraftMovement(null);
      setVersionCompare(null);
      setUndoStack([]);
      setRedoStack([]);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleCompareSetupVersions(
    leftVersionId: string,
    rightVersionId: string,
  ): Promise<void> {
    if (!backendTreatment || !activeCase) {
      setError("Comparing setup versions requires an active treatment session.");
      return;
    }
    try {
      setVersionCompare(
        await api.compareTreatmentVersions(activeCase.id, leftVersionId, rightVersionId),
      );
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function refreshFoundation(task: () => Promise<Case>): Promise<void> {
    setError(null);
    startBusy("Saving case");
    try {
      setActiveCase(await task());
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleSubmitCreateCase(input: CreateCaseFormInput): Promise<void> {
    setError(null);
    startBusy("Creating case");
    setScanLoadState("LOADING_SCANS");
    try {
      const result = await submitCreateCase(api, input);
      if (result.fixtureUsed) {
        throw new Error("Create Case refused fixture substitution.");
      }
      if (!input.upperFile || !input.lowerFile) {
        throw new Error("Upper and Lower scans are required.");
      }
      const created = (await api.getCase(result.caseId)) as Case;
      if (created.id !== result.caseId) {
        throw new Error("Created case identity did not match the upload session.");
      }
      setScreen2PreviewOnlyCaseId(null);
      setAutomaticFlowCaseId(created.id);
      setActiveCase(created);
      setPatientReference(result.patientReference);
      setValidation(result.lowerValidation);
      setPipelineDiagnostic(null);
      setDentalIntelligence(null);
      setBackendTreatment(false);
      const uploads = archUploadsFromCase(created) as Record<Arch, ArchUpload>;
      setArchUploads({
        upper: {
          ...EMPTY_UPLOAD,
          ...uploads.upper,
          filename: result.upperFilename,
          size: input.upperFile.size,
          state: result.upperValidation.is_valid ? "valid" : "invalid",
          validation: result.upperValidation,
        },
        lower: {
          ...EMPTY_UPLOAD,
          ...uploads.lower,
          filename: result.lowerFilename,
          size: input.lowerFile.size,
          state: result.lowerValidation.is_valid ? "valid" : "invalid",
          validation: result.lowerValidation,
        },
      });
      setFileInputKeys((current) => ({ upper: current.upper + 1, lower: current.lower + 1 }));
      // Keep scan slots empty until load completes — never enter Edit Scans with null geometry.
      clearRealCaseReview("Case created. Continue with Prepare Scans.", { keepScans: false });
      scanRestoreAttempted.current = null;
      rememberActiveCaseId(created.id);
      workspaceHydrated.current = true;

      // SCREEN 2 shell — loading overlay until real Upper+Lower bytes are ready.
      setWorkspace("analysis");
      setSegmentationSubstep("edit-scans");
      setSegmentationActiveTool("select");
      setBoundaryEditActive(false);
      stopBusy();
      startBusy(SCAN_LOADING_MESSAGE);

      const loaded = await loadCreateCaseScanBuffers({
        caseId: created.id,
        upperFile: input.upperFile,
        lowerFile: input.lowerFile,
        api,
      });
      if (created.id !== result.caseId) {
        throw new Error("Active case changed while loading scans.");
      }
      setOriginalScanBuffers({ upper: loaded.upper, lower: loaded.lower });
      setPreparedScanBuffers({});
      setLocalScanCache({ upper: false, lower: false });
      setScanLoadState("SCANS_READY");
      setScanCameraFrameKey(
        `${created.id}:${result.upperSha256 ?? "u"}:${result.lowerSha256 ?? "l"}`,
      );
      setShowUpper(true);
      setShowLower(true);
      setArchMode("both");

      const scanStore = browserScanViewStore();
      if (scanStore) {
        if (result.upperSha256) {
          void saveVerifiedScanView(scanStore, {
            caseId: created.id,
            arch: "upper",
            expectedSha256: result.upperSha256,
            bytes: loaded.upper,
          }).catch(() => undefined);
        }
        if (result.lowerSha256) {
          void saveVerifiedScanView(scanStore, {
            caseId: created.id,
            arch: "lower",
            expectedSha256: result.lowerSha256,
            bytes: loaded.lower,
          }).catch(() => undefined);
        }
      }
    } catch (err) {
      setScanLoadState("SCAN_LOAD_ERROR");
      const message = (err as Error).message || SCAN_LOAD_ERROR_MESSAGE;
      setError(
        message.includes("Unable to load") || message.includes("download")
          ? SCAN_LOAD_ERROR_MESSAGE
          : message,
      );
      // Fail closed: do not hydrate demo/fixture anatomy on create failure.
      setBackendTreatment(false);
    } finally {
      stopBusy();
    }
  }

  async function handleOpenSavedCase(caseId: string): Promise<void> {
    const id = caseId.trim();
    if (!id) throw new Error("Enter the saved case ID.");
    setError(null);
    startBusy("Opening saved case and verifying original scans");
    try {
      const restored = await api.getCase(id);
      if (restored.id !== id) throw new Error("The server returned a different case ID.");
      const uploads = archUploadsFromCase(restored) as Record<Arch, ArchUpload>;
      const baseArches = archesWithProductBase({
        upper: uploads.upper.intake?.preparation,
        lower: uploads.lower.intake?.preparation,
      });
      const baseVersionKey = (["upper", "lower"] as const)
        .map((arch) => uploads[arch].intake?.preparation?.active?.output_sha256 ?? "-")
        .join(":");
      // Fetch saved presentation and prepared bases alongside the source scans. Screen 2
      // receives all available geometry before its first renderer mount.
      const presentationFetch = api.getReconstructionPresentation(id).catch(() => null);
      const baseHydration = hydrateVerifyBases({ api, caseId: id, eligible: baseArches, have: {} });
      const loaded: Record<Arch, ArrayBuffer> = { upper: new ArrayBuffer(0), lower: new ArrayBuffer(0) };
      const hashes: Record<Arch, string> = { upper: "", lower: "" };
      await Promise.all(([
        "upper",
        "lower",
      ] as const).map(async (arch) => {
        const expectedSha = segmentationSourceSha(uploads[arch].intake);
        if (!expectedSha) {
          throw new Error(`The saved case has no source SHA-256 for ${arch.toUpperCase()}.`);
        }
        const source = await api.downloadOriginalSourceMesh(id, arch);
        const actualSha = await sha256Hex(source.buffer);
        if (source.sha256.toLowerCase() !== expectedSha.toLowerCase() || actualSha !== expectedSha.toLowerCase()) {
          throw new Error(`${arch.toUpperCase()} original scan failed its saved source SHA-256 check.`);
        }
        loaded[arch] = source.buffer;
        hashes[arch] = expectedSha;
      }));

      const scanStore = browserScanViewStore();
      const cacheState = { upper: false, lower: false };
      if (scanStore) {
        const saved = await saveVerifiedScanViews(
          scanStore,
          (["upper", "lower"] as const).map((arch) => ({
            caseId: id,
            arch,
            expectedSha256: hashes[arch],
            bytes: loaded[arch],
            verifiedSha256: hashes[arch],
          })),
        );
        cacheState.upper = saved[0] === "stored";
        cacheState.lower = saved[1] === "stored";
      }

      // Hydrate the persisted presentation before Screen 2 mounts its WebGL scene.
      // Mounting the raw scans first and then swapping in the saved meshes paid for
      // two full scene builds during every saved-case open.
      const [presentation, bases] = await Promise.all([presentationFetch, baseHydration]);
      await hydrateReconstructionForCase(id, presentation);
      setVerifyBase({ key: `${id}|${baseVersionKey}`, buffers: bases });

      setActiveCase(restored);
      setScreen2PreviewOnlyCase(window.localStorage, id);
      setScreen2PreviewOnlyCaseId(id);
      setAutomaticFlowCaseId(null);
      setPatientReference(restored.patient_reference ?? "");
      setArchUploads(uploads);
      setValidation(null);
      setPipelineDiagnostic(null);
      setDentalIntelligence(null);
      setBackendTreatment(false);
      setOriginalScanBuffers(loaded);
      setPreparedScanBuffers({});
      setLocalScanCache(cacheState);
      setScanLoadState("SCANS_READY");
      setScanCameraFrameKey(`${id}:${hashes.upper}:${hashes.lower}`);
      setShowUpper(true);
      setShowLower(true);
      setShowOriginal(false);
      setShowSegmentation(true);
      setSegmentationLabelView("original");
      setSegmentationResultKey(null);
      setToothIdentity(null);
      setPartialSegmentation(null);
      setSegmentationActiveTool("select");
      setBoundaryEditActive(false);
      setArchMode("both");
      workspaceHydrated.current = true;
      setWorkspace("analysis");
      rememberScreen2Step(id, "auto-segmentation");
      setSegmentationSubstep("auto-segmentation");
      rememberActiveCaseId(id);
      stopBusy();
    } catch (error) {
      stopBusy();
      throw error;
    }
  }

  function beginCreateCaseSurface(): void {
    setError(null);
    setAutomaticFlowCaseId(null);
    setScreen2PreviewOnlyCaseId(null);
    setActiveCase(null);
    setPatientReference("");
    setValidation(null);
    setPipelineDiagnostic(null);
    setDentalIntelligence(null);
    setArchUploads({ upper: EMPTY_UPLOAD, lower: EMPTY_UPLOAD });
    setFileInputKeys((current) => ({ upper: current.upper + 1, lower: current.lower + 1 }));
    setBackendTreatment(false);
    clearRealCaseReview("Create a case to begin.", { keepScans: false });
    setScanLoadState("IDLE");
    setScanCameraFrameKey("default");
    scanRestoreAttempted.current = null;
    rememberActiveCaseId(null);
    workspaceHydrated.current = true;
    setWorkspace("case-intake");
    setSegmentationSubstep("edit-scans");
  }

  async function handleLoadEngineeringDemo(): Promise<void> {
    setError(null);
    startBusy("Loading engineering demo");
    try {
      const demo = await api.createEngineeringDemo();
      setAutomaticFlowCaseId(null);
      setActiveCase(demo.case);
      setPatientReference(demo.case.patient_reference ?? "");
      setArchUploads(archUploadsFromCase(demo.case) as Record<Arch, ArchUpload>);
      setReviewBundle(demo.review_bundle);
      setBackendTreatment(true);
      setStageIndex(0);
      setPipelineDiagnostic(null);
      setDentalIntelligence(null);
      setWorkspace("staging");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleOpenV1xDoctorDemo(): Promise<void> {
    setError(null);
    startBusy("Opening V1-X doctor demo");
    try {
      const demo = await api.openV1xDoctorDemo();
      // Replace any prior local/fresh case entirely — one active identity only.
      clearRealCaseReview("Opened V1-X doctor demo.", { keepScans: false });
      setActiveCase(demo.case);
      setPatientReference(demo.case.patient_reference ?? "");
      setArchUploads(archUploadsFromCase(demo.case) as Record<Arch, ArchUpload>);
      setReviewBundle(demo.review_bundle);
      setBackendTreatment(Boolean(demo.review_bundle.realDataAvailable));
      setStageIndex(0);
      setPipelineDiagnostic(null);
      setDentalIntelligence(null);
      setValidation(null);
      setFv04SelectedInstanceId(null);
      setReviewArch("upper");
      rememberActiveCaseId(demo.case.id);
      workspaceHydrated.current = true;
      // Doctor demo opens on SEGMENTATION — one primary task, not Setup chrome.
      setWorkspace("analysis");
      setSegmentationSubstep("auto-segmentation");
      setSegmentationActiveTool("select");
      setBoundaryEditActive(false);
      void hydrateReconstructionForCase(demo.case.id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleUploadAndValidate(arch: Arch, file: File): Promise<void> {
    if (!activeCase) return;
    setError(null);
    startBusy(`Uploading ${arch} scan`);
    setBackendTreatment(false);
    clearRealCaseReview("Case preparation in progress. Import both arches to begin.", { keepScans: true });
    setArchUploads((current) => ({
      ...current,
      [arch]: { filename: file.name, size: file.size, state: "uploading", validation: null },
    }));
    try {
      const updated = await api.uploadMesh(activeCase.id, arch, file);
      setActiveCase(updated);
      const meshValidation = await api.validateMesh(activeCase.id, arch);
      const intake = updated.intake_artifacts?.find((item) => item.arch?.arch === arch) ?? null;
      setValidation(meshValidation);
      if (meshValidation.is_valid) {
        void readFileBuffer(file).then((originalScanBuffer) => {
          setOriginalScanBuffers((current) => ({ ...current, [arch]: originalScanBuffer }));
          // The replaced arch shows its new source; the other arch keeps its prepared scan.
          setPreparedScanBuffers((current) => {
            if (!current[arch]) return current;
            const next = { ...current };
            delete next[arch];
            return next;
          });
          setLocalScanCache((current) => ({ ...current, [arch]: false }));
          const scanStore = browserScanViewStore();
          const sha = intake?.sha256;
          if (!scanStore || !sha) return;
          void saveVerifiedScanView(scanStore, {
            caseId: activeCase.id,
            arch,
            expectedSha256: sha,
            bytes: originalScanBuffer,
          }).catch(() => undefined);
        });
      }
      setArchUploads((current) => ({
        ...current,
        [arch]: {
          filename: file.name,
          size: file.size,
          state: meshValidation.is_valid ? "valid" : "invalid",
          validation: meshValidation,
          intake,
        },
      }));
    } catch (err) {
      setError((err as Error).message);
      setArchUploads((current) => ({
        ...current,
        [arch]: { ...current[arch], state: "error" },
      }));
    } finally {
      stopBusy();
    }
  }

  function rememberIntake(arch: Arch, updated: Case): void {
    const intake = updated.intake_artifacts?.find((item) => item.arch?.arch === arch) ?? null;
    setArchUploads((current) => ({
      ...current,
      [arch]: { ...current[arch], intake },
    }));
  }

  async function handlePrepare(arch: Arch, request: PreparationRequest): Promise<void> {
    if (!activeCase) return;
    setError(null);
    const background =
      (request.action === "preview" || request.action === "apply") &&
      (request.operation === "orient" ||
        request.operation === "trim" ||
        request.operation === "cleanup" ||
        request.operation === "smooth" ||
        request.operation === "sculpt" ||
        request.operation === "pinch" ||
        request.operation === "cap" ||
        request.operation === "extrude_base");
    if (background) {
      try {
        const mode = request.action === "preview" ? "preview" : "apply";
        const queued = await api.submitPreparationJob(
          activeCase.id,
          arch,
          request.operation ?? "",
          request.parameters ?? {},
          mode,
        );
        setPreparationJob({ arch, job: queued });
        const finished = await api.waitForPreparationJob(activeCase.id, arch, queued.job_id, (job) => {
          setPreparationJob({ arch, job });
        });
        setPreparationJob({ arch, job: finished });
        if (finished.state === "failed") {
          setError(finished.error?.message ?? "Preparation failed.");
          return;
        }
        if (finished.state === "cancelled") return;
        if (mode === "preview") {
          setPreparationPreview({
            arch,
            body: (finished.result ?? {}) as PreparationPreview,
          });
          return;
        }
        const updated = await api.getCase(activeCase.id);
        setActiveCase(updated);
        setPreparationPreview(null);
        rememberIntake(arch, updated);
        // Reload DERIVED prepared mesh into the viewport — never mutate cached source bytes.
        try {
          const prepared = await api.downloadActivePreparedMesh(activeCase.id, arch);
          setPreparedScanBuffers((current) => ({ ...current, [arch]: prepared }));
        } catch (reloadErr) {
          setError(
            `Preparation applied, but the prepared mesh could not be shown: ${(reloadErr as Error).message}`,
          );
        }
      } catch (err) {
        setError((err as Error).message);
      }
      return;
    }
    startBusy(`Preparing ${arch} scan`);
    try {
      const updated =
        request.action === "undo"
          ? await api.undoPreparation(activeCase.id, arch)
          : request.action === "reset"
            ? await api.resetPreparation(activeCase.id, arch)
            : request.action === "accept"
              ? await api.acceptPreparation(activeCase.id, arch)
              : await api.applyPreparation(
                  activeCase.id,
                  arch,
                  request.operation ?? "",
                  request.parameters ?? {},
                );
      setActiveCase(updated);
      setPreparationPreview(null);
      rememberIntake(arch, updated);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleStartSegmentation(arch: Arch): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      const queued = await api.submitSegmentationJob(activeCase.id, arch);
      setSegmentationJob({ arch, job: queued });
      const finished = await api.waitForSegmentationJob(activeCase.id, arch, queued.job_id, (job) => {
        setSegmentationJob({ arch, job });
      });
      setSegmentationJob({ arch, job: finished });
      const updated = await api.getCase(activeCase.id);
      setActiveCase(updated);
      rememberIntake(arch, updated);
      if (finished.state === "failed" && !finished.blocked) {
        setError(finished.error?.message ?? "Segmentation failed.");
      }
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleStaging(request: {
    action: string;
    staging_id?: string;
    stage_count?: number;
    stage_index?: number;
    status?: string;
    comment?: string;
    actor_role?: string;
    label?: string;
    affected_instances?: string[];
    amount?: number;
    placement_stage?: number;
    removal_stage?: number;
    instance_id?: string;
    attachment_reference?: string;
    record_id?: string;
    definition_id?: string;
    translation?: number[];
    rotation?: number[];
    width?: number;
    height?: number;
    depth?: number;
    auxiliary_type?: string;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      const updated = await api.applyStaging(activeCase.id, reviewArch, request);
      setActiveCase(updated);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleValidation(request: {
    action: string;
    actor_role?: string;
    finding_id?: string;
    review_state?: string;
    comment?: string;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      setActiveCase(await api.applyValidation(activeCase.id, request));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleRefinement(request: {
    action: string;
    actor_role?: string;
    finding_id?: string;
    review_state?: string;
    comment?: string;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      setActiveCase(await api.applyRefinement(activeCase.id, request));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleFinalReview(request: {
    action: string;
    actor_role?: string;
    finding_id?: string;
    comment?: string;
    affected_domain?: string;
    affected_instance?: string;
    affected_stage_index?: number;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      setActiveCase(await api.applyFinalReview(activeCase.id, request));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleManufacturing(request: {
    action?: string;
    actor_role?: string;
    arch?: string;
    stage_index?: number;
    artifact_ids?: string[];
    package_id?: string;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      setActiveCase(await api.applyManufacturingPreparation(activeCase.id, request));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleOcclusion(request: {
    action: string;
    actor_role?: string;
    comment?: string;
    finding?: string;
    review_state?: string;
    bite_source_id?: string;
    source_hash?: string;
    method?: string;
    method_version?: string;
    evaluate_against?: string;
    stage_index?: number;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      const updated = await api.applyOcclusion(activeCase.id, request);
      setActiveCase(updated);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleTreatmentSetup(request: {
    action: string;
    setup_id?: string;
    instance_id?: string;
    translation?: number[];
    rotation?: number[];
    comment?: string;
    actor_role?: string;
    status?: string;
    label?: string;
    expected_version?: number;
    coordinate_frame?: string;
    version?: number;
    override?: boolean;
    operation?: string;
  }): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      const updated = await api.applyTreatmentSetup(activeCase.id, reviewArch, request);
      setActiveCase(updated);
      rememberIntake(reviewArch, updated);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleSegmentationReview(arch: Arch, request: SegmentationReviewRequest): Promise<void> {
    if (!activeCase) return;
    setError(null);
    try {
      const updated = await api.reviewSegmentation(activeCase.id, arch, request.action, request);
      setActiveCase(updated);
      rememberIntake(arch, updated);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleCancelPreparationJob(): Promise<void> {
    if (!activeCase || !preparationJob) return;
    try {
      const cancelled = await api.cancelPreparationJob(
        activeCase.id,
        preparationJob.arch,
        preparationJob.job.job_id,
      );
      setPreparationJob({ arch: preparationJob.arch, job: cancelled });
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function handleRemoveMesh(arch: Arch): Promise<void> {
    if (!activeCase) return;
    setError(null);
    startBusy(`Removing ${arch} scan`);
    try {
      setActiveCase(await api.removeMesh(activeCase.id, arch));
      const scanStore = browserScanViewStore();
      if (scanStore) {
        void deleteLocalScanViews(scanStore, { caseId: activeCase.id, arch }).catch(() => undefined);
      }
      setLocalScanCache((current) => ({ ...current, [arch]: false }));
      setOriginalScanBuffers((current) => {
        const next = { ...current };
        delete next[arch];
        return next;
      });
      setPreparationPreview((current) => (current?.arch === arch ? null : current));
      setArchUploads((current) => ({ ...current, [arch]: EMPTY_UPLOAD }));
      setFileInputKeys((current) => ({ ...current, [arch]: current[arch] + 1 }));
      setPipelineDiagnostic(null);
      setDentalIntelligence(null);
      clearRealCaseReview("Case preparation in progress. Import both arches to begin.", {
        keepScans: true,
      });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  async function handleGeneratePlan(): Promise<void> {
    if (!activeCase) return;
    if (import.meta.env.MODE !== "test") {
      setError(null);
      startBusy("Starting case analysis");
      try {
        const status = await api.startProcessing(activeCase.id);
        setProcessingStatus(status);
        if (status.stage_status !== "PROCESSING") stopBusy();
      } catch (err) {
        setError((err as Error).message);
        stopBusy();
      }
      return;
    }
    setError(null);
    startBusy("Running analysis pipeline");
    try {
      const [upperDiagnostic, lowerDiagnostic] = await Promise.all([
        api.processPipeline(activeCase.id, "upper"),
        api.processPipeline(activeCase.id, "lower"),
      ]);
      setPipelineDiagnostic(
        upperDiagnostic.state === "model_unavailable"
          ? upperDiagnostic
          : {
              ...lowerDiagnostic,
              tooth_instances: [
                ...(upperDiagnostic.tooth_instances ?? []),
                ...(lowerDiagnostic.tooth_instances ?? []),
              ],
              tooth_instance_count:
                upperDiagnostic.tooth_instance_count + lowerDiagnostic.tooth_instance_count,
              duplicate_fdi_numbers: [
                ...(upperDiagnostic.duplicate_fdi_numbers ?? []),
                ...(lowerDiagnostic.duplicate_fdi_numbers ?? []),
              ],
              missing_fdi_numbers: [
                ...(upperDiagnostic.missing_fdi_numbers ?? []),
                ...(lowerDiagnostic.missing_fdi_numbers ?? []),
              ],
              excluded_fragment_count:
                (upperDiagnostic.excluded_fragment_count ?? 0) +
                (lowerDiagnostic.excluded_fragment_count ?? 0),
            },
      );
      const semanticOnlyFixturePlan = [upperDiagnostic, lowerDiagnostic].every(
        (diagnostic) =>
          diagnostic.state === "identification_incomplete" &&
          diagnostic.source_kind === "validated_real_case" &&
          diagnostic.fixture === true &&
          diagnostic.experimental === true,
      );
      if (
        (upperDiagnostic.state !== "planning_ready" ||
          lowerDiagnostic.state !== "planning_ready") &&
        !semanticOnlyFixturePlan
      ) {
        const diagnostic =
          upperDiagnostic.state === "model_unavailable" ? upperDiagnostic : lowerDiagnostic;
        clearRealCaseReview(
          diagnostic.state === "model_unavailable"
            ? "Analysis is waiting for a verified segmentation model."
            : "Analysis needs review before a target setup can be created.",
          { keepScans: true },
        );
        return;
      }
      await api.generatePlan(activeCase.id);
      setReviewBundle(await api.getTreatment(activeCase.id));
      setBackendTreatment(true);
      setStageIndex(0);
      clearSelection();
      setDraftMovement(null);
      await hydrateReconstructionForCase(activeCase.id);
      setWorkspace("analysis");
      setSegmentationSubstep("auto-segmentation");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      stopBusy();
    }
  }

  // Screen 2 automatic segmentation. Doctor markers are never collected or sent; the result is
  // bound to the scan identity it was produced for.
  async function applySegmentationResult(
    caseId: string,
    key: string,
    upperDiagnostic: PipelineDiagnostic,
    lowerDiagnostic: PipelineDiagnostic,
    events: AutoSegEvents,
  ): Promise<boolean> {
    const merged = mergePipelineDiagnostics(upperDiagnostic, lowerDiagnostic);
    const outcome = classifySegmentationRun(upperDiagnostic, lowerDiagnostic);
    if (outcome.kind !== "succeeded") {
      // Fail closed: no teeth reach the viewer; raw runtime text stays in Technical Mode.
      setPipelineDiagnostic(
        outcome.kind === "failed"
          ? failClosedDiagnostic(merged, upperDiagnostic, lowerDiagnostic)
          : merged,
      );
      setSegmentationResultKey(null);
      return false;
    }
    setPipelineDiagnostic(merged);
    setSegmentationResultKey(key);
    if (workspaceRef.current === "case-intake") setWorkspace("analysis");
    events.accepted();
    if (processMode !== "automatic" || screen2PreviewOnly) {
      await hydrateReconstructionForCase(caseId);
      const intelligence = await api.getDentalIntelligence(caseId).catch(() => null);
      if (intelligence) setDentalIntelligence(intelligence);
    }
    return true;
  }

  /** Explicit segmentation request from outside the Segmentation step. */
  function handleReviewSegmentation(): void {
    setWorkspace("analysis");
    setSegmentationSubstep("auto-segmentation");
    if (autoSegmentation.view.failed) autoSegmentation.retry();
    else autoSegmentation.run();
  }

  /**
   * Tooth identity for both arches of the persisted run (derived once server-side and cached by
   * scan SHA, resolver version and run time). Null unless both arches are derived.
   */
  async function deriveToothIdentity(caseId: string, key: string): Promise<CaseToothIdentity | null> {
    const [upper, lower] = await Promise.all([
      api.getToothIdentity(caseId, "upper").catch(() => null),
      api.getToothIdentity(caseId, "lower").catch(() => null),
    ]);
    if (!archIdentityDerived(upper, "upper") || !archIdentityDerived(lower, "lower")) return null;
    return { key, byArch: { upper: upper!, lower: lower! } };
  }

  async function restorePersistedSegmentation(key: string, events: AutoSegEvents): Promise<AutoSegOutcome> {
    const caseId = activeCase?.id;
    if (!caseId || !key.startsWith(`${caseId}|`)) return false;
    const [upper, lower] = await Promise.all([
      api.getLatestPipeline(caseId, "upper"),
      api.getLatestPipeline(caseId, "lower"),
    ]);
    if (upper.state !== "ready" || lower.state !== "ready" || !upper.result || !lower.result) {
      return false;
    }
    const failed = [upper, lower].filter((run) => run.state === "failed");
    if (failed.length > 0) {
      const unavailable = failed.some((run) => {
        const state = run.result?.state;
        const truth = run.result?.segmentation_truth_state;
        return state === "model_unavailable" || truth === "blocked_by_environment";
      });
      if (unavailable) {
        return {
          ok: false,
          failure: "unavailable",
          retryable: false,
        };
      }
      // Old ONNX/no-weights or transient failures are not terminal for a
      // case. Return to restore-none so Automation retries with the current backend.
      return false;
    }
    const identity = await deriveToothIdentity(caseId, key);
    if (!identity) return false;
    setToothIdentity(identity);
    return applySegmentationResult(caseId, key, upper.result, lower.result, events);
  }

  async function runAutomaticSegmentation(
    key: string,
    events: AutoSegEvents,
    arches?: readonly ("upper" | "lower")[],
  ): Promise<AutoSegOutcome> {
    const caseId = activeCase?.id;
    if (!caseId || !bothArchesValid || !key.startsWith(`${caseId}|`)) return false;
    setError(null);
    setToothIdentity(null);
    setPartialSegmentation({ key, diagnostics: {} });
    const requested = new Set(arches ?? (["upper", "lower"] as const));
    const segmentArch = async (arch: "upper" | "lower") => {
      if (!requested.has(arch)) {
        const saved = await api.getLatestPipeline(caseId, arch).catch(() => null);
        if (saved?.state === "ready" && saved.result && !archFailed(saved.result)) {
          events.arch(arch, true);
          return saved.result;
        }
      }
      const diagnostic = await api.processPipeline(caseId, arch);
      const ok = !archFailed(diagnostic);
      events.arch(arch, ok);
      // Each arch appears with its teeth as soon as it is segmented.
      if (ok) {
        setPartialSegmentation((current) =>
          current?.key === key
            ? { key, diagnostics: { ...current.diagnostics, [arch]: diagnostic } }
            : current,
        );
      }
      return diagnostic;
    };
    try {
      // TGNet's verified CPU path peaks at roughly 3.5 GiB per arch. Run one
      // official model process at a time; each completed arch is shown immediately.
      const upperDiagnostic = await segmentArch("upper");
      const lowerDiagnostic = await segmentArch("lower");
      const outcome = classifySegmentationRun(upperDiagnostic, lowerDiagnostic);
      if (outcome.kind !== "succeeded") {
        await applySegmentationResult(caseId, key, upperDiagnostic, lowerDiagnostic, events);
        return {
          ok: false,
          failure: outcome.retryable ? "segmentation" : "unavailable",
          retryable: outcome.retryable,
          reasons: outcome.reasons,
        };
      }
      events.identifying();
      const reviewableSemanticSegmentation =
        upperDiagnostic.state === "identification_incomplete" &&
        lowerDiagnostic.state === "identification_incomplete" &&
        upperDiagnostic.experimental === true &&
        lowerDiagnostic.experimental === true &&
        (
          (
            upperDiagnostic.backend === "toothgroupnet" &&
            lowerDiagnostic.backend === "toothgroupnet" &&
            upperDiagnostic.fixture === false &&
            lowerDiagnostic.fixture === false
          ) ||
          (
            upperDiagnostic.source_kind === "validated_real_case" &&
            lowerDiagnostic.source_kind === "validated_real_case" &&
            upperDiagnostic.fixture === true &&
            lowerDiagnostic.fixture === true
          )
        );
      if (reviewableSemanticSegmentation) {
        setToothIdentity(null);
      } else {
        const identity = await deriveToothIdentity(caseId, key);
        if (!identity) return "identity";
        setToothIdentity(identity);
      }
      return await applySegmentationResult(caseId, key, upperDiagnostic, lowerDiagnostic, events);
    } finally {
      setPartialSegmentation((current) => (current?.key === key ? null : current));
    }
  }

  const workspaceLabel =
    experienceMode === "doctor" ? workflowDoctorLabel(workspace) : workflowLabel(workspace);
  const canShowScene = sceneGraph !== null;
  const scanPrimary = importedScanIsPrimary({
    workspace,
    toothCount: activeReviewStage?.teeth.length ?? 0,
    hasScan: Boolean(originalScanBuffers.upper || originalScanBuffers.lower),
  });
  const showStageTimeline =
    (workspace === "treatment-setup" ||
      workspace === "staging" ||
      workspace === "refinement" ||
      workspace === "validation" ||
      workspace === "production") &&
    treatmentAvailable;

  function handleSelectProductionItem(id: ProductionItemId): void {
    setSelectedProductionItemId(id);
    if (id === "validation") {
      setWorkspace("validation");
      return;
    }
    if (id === "setup") {
      setWorkspace("treatment-setup");
      return;
    }
    if (id === "staging" || id === "attachments" || id === "source") {
      setWorkspace("staging");
      if (id === "attachments") setApplianceMode("attachment");
    }
  }

  function handleSelectValidationFinding(finding: PresentedFinding): void {
    setSelectedFindingId(finding.id);
    if (finding.stageIndex != null) {
      setStageIndex(finding.stageIndex);
      setIsPlaying(false);
    }
    const toothKey = resolveFindingToothKey(finding, reviewTeeth);
    if (toothKey) {
      handleSelectTooth(toothKey);
      issueCamera({ type: "fit-selection", keys: [toothKey] });
    }
  }

  function requestNewCase(): void {
    if (activeCase) {
      setConfirmNewCaseOpen(true);
      return;
    }
    beginCreateCaseSurface();
  }

  function focusScanInput(which: "upper" | "lower"): void {
    setWorkspace("case-intake");
    window.requestAnimationFrame(() => {
      document.getElementById(which === "lower" ? "lower-stl" : "upper-stl")?.focus();
    });
  }

  async function handleCancelProcessing(): Promise<void> {
    if (!activeCase) return;
    try {
      const status = await api.cancelProcessing(activeCase.id);
      setProcessingStatus(status);
      stopBusy();
    } catch (err) {
      setError((err as Error).message);
    }
  }

  function handleNextAction(action: NextAction): void {
    if (action.id === "create-case") {
      requestNewCase();
      return;
    }
    if (action.id === "import-scans") {
      focusScanInput(action.label.includes("lower") && !action.label.includes("upper") ? "lower" : "upper");
      return;
    }
    if (action.id === "resolve-segmentation-environment" || action.id === "review-unresolved") {
      setWorkspace("analysis");
      return;
    }
    if (action.id === "review-segmentation" || action.id === "retry-segmentation") {
      void handleReviewSegmentation();
      return;
    }
    if (action.id === "review-treatment-dependency" || action.id === "open-treatment-plan") {
      setDependencyNotice(null);
      setWorkspace("treatment-setup");
      return;
    }
    if (action.id === "create-treatment-plan") {
      void handleGeneratePlan();
      return;
    }
    if (action.id === "open-staging") {
      setWorkspace("staging");
      return;
    }
    if (action.id === "regenerate-staging") {
      setWorkspace("staging");
      void handleRegenerateStaging();
      return;
    }
    if (action.id === "refresh-validation") {
      setWorkspace("staging");
      void handleRecalculate();
      return;
    }
    if (action.id === "review-findings") {
      setWorkspace("validation");
      return;
    }
    if (action.id === "review-production") {
      setWorkspace("production");
      return;
    }
    if (action.id === "export-package") {
      void handleExportRequest();
      return;
    }
    if (action.id === "cancel-processing") {
      void handleCancelProcessing();
    }
  }

  function issueCamera(command: CameraCommand): void {
    setCameraCommand({ nonce: Date.now(), command });
  }

  function handleTool(id: string): void {
    if (id === "fit-case") issueCamera({ type: "fit-case" });
    else if (id === "fit-arch") {
      issueCamera({ type: "fit-arch", arch: archMode === "lower" ? "lower" : "upper" });
    } else if (id === "fit-selection") {
      const keys = [
        ...(selectedTooth ? [selectedTooth] : []),
        ...multiSelectedKeys.filter((key) => key !== selectedTooth),
      ];
      if (keys.length > 0) issueCamera({ type: "fit-selection", keys });
    } else if (id === "view-occlusal") issueCamera({ type: "preset", preset: "occlusal" });
    else if (id === "view-front") issueCamera({ type: "preset", preset: "front" });
    else if (id === "view-lateral") issueCamera({ type: "preset", preset: "right" });
    else if (id === "view-left") issueCamera({ type: "preset", preset: "left" });
    else if (id === "view-upper") issueCamera({ type: "preset", preset: "upper" });
    else if (id === "view-lower") issueCamera({ type: "preset", preset: "lower" });
    else if (id === "reset-view") issueCamera({ type: "reset" });
    else if (id === "arch-upper") setArchMode("upper");
    else if (id === "arch-lower") setArchMode("lower");
    else if (id === "arch-both") setArchMode("both");
    else if (id === "labels") setLabelMode((mode) => nextLabelMode(mode));
    else if (id === "gingiva") setShowGingiva((value) => !value);
    else if (id === "segmentation") setShowSegmentation((value) => !value);
    else if (id === "wireframe") setWireframe((value) => !value);
    else if (id === "movement") setShowMovementVectors((value) => !value);
    else if (id === "target") setShowTargetGhost((value) => !value);
    else if (id === "isolate") setIsolateSelectedTooth((value) => !value);
    else if (id === "undo" && viewportCommandMutatesClinicalState(id)) void handleUndo();
    else if (id === "redo" && viewportCommandMutatesClinicalState(id)) void handleRedo();
    else if (id === "cancel-processing") void handleCancelProcessing();
    else if (id === "retry-segmentation") void handleReviewSegmentation();
    else if (id === "regenerate-staging") void handleRegenerateStaging();
  }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isTextEntryTarget(event.target)) return;
      // UX-3 CAD shortcuts (treatment-setup only; avoid conflicting with typing).
      if (!event.metaKey && !event.ctrlKey && !event.altKey) {
        if (workspace === "treatment-setup") {
          if (event.key === "m" || event.key === "M") {
            event.preventDefault();
            setSetupActiveTool("move");
            return;
          }
          if (event.key === "r" || event.key === "R") {
            event.preventDefault();
            setSetupActiveTool("rotate");
            return;
          }
        }
        if (
          (workspace === "staging" ||
            workspace === "refinement" ||
            workspace === "treatment-setup") &&
          treatmentAvailable
        ) {
          if (event.key === "ArrowLeft") {
            event.preventDefault();
            setStageIndex((index) => Math.max(0, index - 1));
            setIsPlaying(false);
            return;
          }
          if (event.key === "ArrowRight") {
            event.preventDefault();
            setStageIndex((index) => Math.min(reviewBundle.stages.length - 1, index + 1));
            setIsPlaying(false);
            return;
          }
          if (event.key === " ") {
            event.preventDefault();
            setIsPlaying((playing) => !playing);
            return;
          }
        }
      }
      const shortcut = matchWorkspaceShortcut(event);
      if (!shortcut) return;
      if (shortcut === "delete") {
        deleteShortcutEffect();
        return;
      }
      const command = commandIdForShortcut(shortcut);
      if (!command) return;
      event.preventDefault();
      if (command === "clear-selection") {
        handleCancelEdit();
        handleClearSelection();
      } else handleTool(command);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const reviewTeeth = pipelineReviewStage?.teeth ?? activeReviewStage?.teeth ?? [];
  const segmentationReview = buildSegmentationReviewModel({
    diagnostic: pipelineDiagnostic,
    teeth: reviewTeeth,
    patientReference: activeCase?.patient_reference ?? patientReference,
    sourceKind: reviewBundle.sourceKind ?? null,
  });
  const treatmentUnlocked =
    backendTreatment || treatmentSetupAllowed(segmentationReview.kind) || screen2AcceptedCurrent;
  const laterStageLocked =
    (workspace === "staging" ||
      workspace === "refinement" ||
      workspace === "validation" ||
      workspace === "production") &&
    !treatmentAvailable;
  const treatmentSetupLocked = workspace === "treatment-setup" && !treatmentUnlocked;
  const dentalEntries = buildDentalMapEntries(reviewTeeth);
  const presentationLabels = buildPresentationToothLabels(reviewTeeth);
  const stagingDocForAppliances = activeCase?.staging_documents?.[reviewArch] ?? null;
  const appliancePlan = activeStagingPlan(stagingDocForAppliances);
  const applianceIndicators = buildToothApplianceCounts({
    teeth: reviewTeeth,
    iprSites: reviewBundle.iprSites,
    attachmentSites: reviewBundle.attachmentSites,
    plan: appliancePlan,
  });
  const presentationByRef = new Map(presentationLabels.map((label) => [label.toothRef, label]));
  const selectedMapKeys = [
    ...(selectedTooth ? [selectedTooth] : []),
    ...multiSelectedKeys.filter((key) => key !== selectedTooth),
  ];
  const selectedReviewTooth = reviewTeeth.find((tooth) => toothReviewLabel(tooth).toothRef === selectedTooth) ?? null;
  const selectedReviewLabel = selectedReviewTooth ? toothReviewLabel(selectedReviewTooth) : null;
  const selectedPresentation = selectedTooth ? presentationByRef.get(selectedTooth) ?? null : null;
  const selectedDoctorLabel = selectedPresentation
    ? doctorModeToothLabel(selectedPresentation)
    : selectedReviewLabel?.text ?? null;
  const upperPresentationCount = presentationLabels.filter((label) => label.arch === "upper").length;
  const lowerPresentationCount = presentationLabels.filter((label) => label.arch === "lower").length;
  const feedback = buildFeedbackModel({
    stageStatus: processingStatus?.stage_status ?? null,
    userMessage: processingStatus?.user_message ?? null,
    elapsedSeconds: processingStatus?.elapsed_seconds ?? null,
    errorCode: processingStatus?.error_code ?? null,
    phase: processingStatus?.current_stage ?? null,
    serverProgress:
      processingStatus?.stage_status === "PROCESSING" ? processingStatus.overall_progress : null,
    remainingTime: processingStatus?.remaining_time ?? null,
    segmentation: segmentationReview,
  });
  const selectedEntries = dentalEntries.filter((entry) => selectedMapKeys.includes(entry.toothRef));
  const groupArches = [...new Set(selectedEntries.map((entry) => entry.arch).filter(Boolean))].join(", ");
  const unresolvedFlags = selectedEntries.map((entry) => entry.unresolved);
  const groupIdentity =
    unresolvedFlags.length === 0
      ? null
      : unresolvedFlags.every((flag) => flag === unresolvedFlags[0])
        ? "same"
        : "mixed";
  const stagingFreshnessValue =
    reviewBundle.smartStaging?.meta?.freshness ?? reviewBundle.smartStaging?.freshness ?? null;
  const validationFreshnessValue = reviewBundle.validationCapability?.freshness ?? null;
  const asFreshness = (value: string | null): "stale" | "current" | "unavailable" | null => {
    if (!value) return null;
    if (value === "stale" || value === "current") return value;
    return "unavailable";
  };
  const workflow = resolveWorkflow({
    activeStep: workspace,
    hasCase: Boolean(activeCase),
    upperReady: archUploads.upper.state === "valid",
    lowerReady: archUploads.lower.state === "valid",
    segmentationKind: segmentationReview.kind,
    hasTreatment: treatmentAvailable,
    hasTarget: targetStage !== null,
    stagingFreshness: asFreshness(stagingFreshnessValue),
    stagingCount: treatmentAvailable ? reviewBundle.stages.length : 0,
    validationFreshness: asFreshness(validationFreshnessValue),
    hasValidationRun: reviewBundle.validationCapability != null || reviewBundle.validationSummary != null,
    productionReachable: treatmentAvailable,
    productionLimited: !reviewBundle.productionCad,
    editCount: reviewBundle.editHistory.length,
    isBusy,
    stageStatus: processingStatus?.stage_status ?? null,
    canCancelProcessing: Boolean(activeCase && processingStatus?.job_id),
    canRegenerateStaging: treatmentAvailable,
    canRefreshValidation: treatmentAvailable,
    unresolvedIdentityCount: segmentationReview.countsAvailable
      ? reviewTeeth.filter((tooth) => !toothReviewLabel(tooth).fdiAuthoritative).length
      : null,
  });
  const workflowSteps = workflow.steps;
  const nextAction = workflow.nextAction;
  const activeWorkflowStep = workflowSteps.find((step) => step.current) ?? workflowSteps[0];
  const scanAnalyzing =
    isScanWorkspace(workspace) &&
    (processingStatus?.stage_status === "PROCESSING" ||
      (isBusy && /analy/i.test(busyActivity ?? "")));
  const scanPhase = presentScanWorkflow({
    hasCase: Boolean(activeCase),
    scansReady: bothArchesValid,
    segmentationKind: segmentationReview.kind,
    processing: scanAnalyzing,
    segmentedToothCount: reviewTeeth.filter((tooth) => tooth.vertices.length > 0).length,
  });
  const scanActionLabel = isScanWorkspace(workspace)
    ? scanHeaderActionLabel(scanPhase, nextAction?.label ?? null)
    : null;
  const orientationBase = workflowOrientation({
    stepLabel: activeWorkflowStep?.state.replaceAll("_", " ") ?? workspaceLabel,
    blockReason: dependencyNotice ?? activeWorkflowStep?.reason ?? activeWorkflowStep?.emptyState.why ?? null,
    next: nextAction,
  });
  const orientation = isScanWorkspace(workspace)
    ? {
        where: scanPhase.step,
        now: orientationBase.now,
        next: scanActionLabel ?? scanPhase.step,
      }
    : orientationBase;
  const openWorkflowStep = (id: WorkflowStepId): void => {
    const decision = resolveWorkflowNavigation(workflowSteps, id);
    if (decision.intent === "stay") return;
    if (decision.intent === "explain") {
      setDependencyNotice(decision.reason);
      // Locked clinical stages open a prerequisite shell. Intake/Analysis early gates stay put.
      if (
        id === "treatment-setup" ||
        id === "staging" ||
        id === "refinement" ||
        id === "validation" ||
        id === "production"
      ) {
        setWorkspace(id);
      }
      return;
    }
    setDependencyNotice(decision.showDependency ? decision.reason : null);
    setWorkspace(id);
  };
  const validationFindingCount = reviewBundle.validationCapability
    ? reviewBundle.validationCapability.summary.finding_count
    : reviewBundle.validationSummary
      ? reviewBundle.validationSummary.findings.length
      : null;
  const validationDataAvailable = reviewBundle.validationCapability != null || reviewBundle.validationSummary != null;
  const intakeReadiness = buildCaseIntakeReadiness({
    hasCase: Boolean(activeCase),
    upperState: archUploads.upper.state,
    lowerState: archUploads.lower.state,
  });
  const selectedMeshes = reviewTeeth.filter((tooth) =>
    selectedMapKeys.includes(toothReviewLabel(tooth).toothRef),
  );
  const editableFlags = selectedMeshes.map((tooth) => {
    if (!treatmentAvailable || !tooth.movement) return false;
    return !tooth.movement.locked && !tooth.movement.excluded;
  });
  const groupEditable =
    selectedMapKeys.length < 2
      ? null
      : editableFlags.every(Boolean)
        ? "all"
        : editableFlags.some(Boolean)
          ? "mixed"
          : "none";
  const formatStoredMovement = (
    movement: { translationX: number; translationY: number; translationZ: number; rotation: number } | null | undefined,
  ): string | null => {
    if (!movement) return null;
    return `${movement.translationX.toFixed(2)} ${movement.translationY.toFixed(2)} ${movement.translationZ.toFixed(2)} mm · ${movement.rotation.toFixed(2)}°`;
  };
  const currentMovement = draftMovement ?? selectedFixtureTooth?.movement ?? null;
  const targetMovement = treatmentAvailable ? (currentProposalTooth?.movement ?? null) : null;
  const oneToothEditing =
    selectedMapKeys.length === 1 &&
    (workspace === "treatment-setup" || workspace === "refinement") &&
    treatmentAvailable;
  const inspectorModel = buildInspectorModel({
    minimized: inspectorMinimized,
    patientReference: activeCase?.patient_reference ?? patientReference,
    caseId: activeCase?.id ?? null,
    segmentation: segmentationReview,
    selected: selectedMapKeys.length === 1 ? selectedReviewLabel : null,
    selectionCount: selectedMapKeys.length,
    confidence: selectedReviewTooth?.confidence ?? null,
    treatmentAvailable,
    operation: feedback.state,
    phase: processingStatus?.current_stage ?? null,
    groupArches: groupArches || null,
    groupIdentity,
    groupEditable,
    workspace,
    elapsedLabel: feedback.elapsedLabel,
    serverProgressLabel:
      processingStatus?.stage_status === "PROCESSING" &&
      typeof processingStatus.overall_progress === "number" &&
      Number.isFinite(processingStatus.overall_progress)
        ? `Server reported ${Math.round(processingStatus.overall_progress)}`
        : null,
    failureMessage:
      feedback.state === "failed" ? (processingStatus?.user_message?.trim() || null) : null,
    transform:
      selectedMapKeys.length === 1
        ? {
            current: formatStoredMovement(currentMovement),
            target: formatStoredMovement(targetMovement),
            locked: draftMovement ? Boolean(draftMovement.locked) : null,
            excluded: draftMovement ? Boolean(draftMovement.excluded) : null,
            editable: oneToothEditing ? canTransformTooth(draftMovement) : null,
          }
        : null,
    facts: {
      readiness: intakeReadiness.completenessLabel,
      nextAction: nextAction?.label ?? null,
      version: reviewBundle.versionId ? reviewBundle.versionId.slice(0, 12) : null,
      savedVersions: reviewBundle.treatmentSetup?.versions.length ?? null,
      stale: asFreshness(stagingFreshnessValue) === "stale",
      limits: treatmentAvailable ? "No movement limits are configured" : null,
      stageCount: treatmentAvailable ? reviewBundle.stages.length : null,
      stageIndex: treatmentAvailable ? stageIndex : null,
      freshness:
        workspace === "validation"
          ? validationFreshnessValue
          : stagingFreshnessValue,
      editCount: reviewBundle.editHistory.length,
      findingCount: validationFindingCount,
      unavailableChecks: reviewBundle.validationCapability?.summary.unavailable_checks ?? null,
      truth:
        workspace === "production"
          ? (reviewBundle.productionCad?.overall_truth_state ?? null)
          : (reviewBundle.validationCapability?.overall_truth_state ?? null),
      severity: reviewBundle.validationCapability?.overall_check_state ?? null,
      source: reviewBundle.productionCad?.binding.source_kind ?? null,
      qc: reviewBundle.productionCad?.export_state ?? null,
      preparation:
        (["upper", "lower"] as const)
          .flatMap((arch) => {
            if (archUploads[arch].state === "empty") return [];
            const readiness = archUploads[arch].intake?.preparation?.readiness ?? "NOT_PREPARED";
            return [`${arch} ${readiness}`];
          })
          .join(" · ") || null,
      preparationJob: preparationJob
        ? [
            preparationJob.arch,
            preparationJob.job.operation ?? "preparation",
            preparationJob.job.state ?? "queued",
            typeof preparationJob.job.progress === "number"
              ? `${Math.round(preparationJob.job.progress * 100)}%`
              : null,
            typeof preparationJob.job.duration_ms === "number"
              ? `${Math.round(preparationJob.job.duration_ms)} ms`
              : null,
          ]
            .filter(Boolean)
            .join(" ")
        : null,
      segmentation: (["upper", "lower"] as const)
        .flatMap((arch) => {
          const record = archUploads[arch].intake?.segmentation;
          if (!record?.capability_state && !record?.active_run && !segmentationJob) return [];
          const state = record?.availability ?? record?.capability_state ?? segmentationJob?.job.state;
          return state ? [`${arch} ${state}`] : [];
        })
        .join(" · ") || (segmentationJob ? `${segmentationJob.arch} ${segmentationJob.job.state ?? "queued"}` : null),
      segmentationIdentity: (["upper", "lower"] as const)
        .map((arch) => archUploads[arch].intake?.segmentation?.semantic_identity)
        .find(Boolean) ?? (segmentationJob ? "NOT_ESTABLISHED" : null),
    },
    productionNote: reviewBundle.productionCad
      ? reviewBundle.productionCad.overall_truth_state.replaceAll("_", " ")
      : treatmentAvailable
        ? "Manufacturing capabilities are not available"
        : null,
  });
  const toolbar = resolveToolbar({
    workspace,
    hasCase: Boolean(activeCase),
    sceneAvailable: canShowScene,
    segmentationKind: segmentationReview.kind,
    selectionCount: selectedMapKeys.length,
    groupIdentity,
    archMode,
    isolateActive: isolateSelectedTooth,
    labelMode,
    gingivaVisible: showGingiva,
    segmentationVisible: showSegmentation,
    wireframe,
    movementVisible: showMovementVectors,
    targetVisible: showTargetGhost,
    treatmentAvailable,
    targetGeometryExists: targetStage !== null,
    validationAvailable: validationDataAvailable || validation != null,
    validationFindingCount: validationFindingCount != null && validationFindingCount > 0 ? validationFindingCount : null,
    stagingCount: treatmentAvailable ? reviewBundle.stages.length : 0,
    stagingStale: asFreshness(stagingFreshnessValue) === "stale",
    canTransform: treatmentAvailable && canTransformTooth(draftMovement),
    canUndo: undoStack.length > 0,
    canRedo: redoStack.length > 0,
    canCancelProcessing: Boolean(activeCase && processingStatus?.job_id && processingStatus.stage_status === "PROCESSING"),
    canRetrySegmentation:
      segmentationReview.kind === "failed" ||
      processingStatus?.stage_status === "CANCELLED" ||
      processingStatus?.stage_status === "INTERRUPTED",
    commitOwnedByInspector: oneToothEditing,
    canRegenerateStaging: treatmentAvailable,
    stageStatus: processingStatus?.stage_status ?? null,
    suppressedIds: [
      ...(nextAction ? [nextAction.id] : []),
      ...(workspace === "staging" ? ["regenerate-staging"] : []),
      ...(loadingPresentation ? ["cancel-processing"] : []),
    ],
    manipulationOwnedByToothToolbar: Boolean(
      selectedTooth && (workspace === "treatment-setup" || workspace === "refinement"),
    ),
  });
  const widgets = resolveWidgets({
    selectionCount: selectedMapKeys.length,
    selectionLabel: selectedReviewLabel?.text ?? null,
    selectionArch: selectedReviewLabel?.arch ?? null,
    groupArches: groupArches || null,
    groupIdentity,
    identityUnresolved: selectedReviewLabel ? !selectedReviewLabel.fdiAuthoritative : unresolvedFlags.some(Boolean),
    fixture: Boolean(selectedReviewLabel?.fixture || segmentationReview.kind === "fixture_test_only" || reviewBundle.fixture),
    provenanceLabel: segmentationReview.provenanceLabel || null,
    provenanceStripVisible: workspace !== "analysis" && Boolean(pipelineDiagnostic),
    processing: processingStatus?.stage_status === "PROCESSING",
    processingOwnedByStatus: Boolean(loadingPresentation),
    phase: processingStatus?.current_stage ?? null,
    elapsedLabel: feedback.elapsedLabel,
    serverProgress:
      typeof processingStatus?.overall_progress === "number" ? processingStatus.overall_progress : null,
    canCancel: Boolean(processingStatus?.job_id),
    targetGeometryExists: targetStage !== null,
    showTarget: showTargetGhost,
    showCurrent: true,
    stagingCount: treatmentAvailable ? reviewBundle.stages.length : 0,
    stagingIndex: treatmentAvailable ? stageIndex : null,
    stagingStale: asFreshness(stagingFreshnessValue) === "stale",
    stagingTimelineVisible: showStageTimeline,
    validationAvailable: validationDataAvailable,
    validationFindingCount: validationFindingCount != null && validationFindingCount > 0 ? validationFindingCount : null,
    validationPanelVisible: workspace === "validation",
    dependencyText: orientation.now,
    orientationVisible: true,
  });
  const doctorPrimaryToolIds = new Set([
    "fit-case",
    "view-front",
    "view-lateral",
    "view-left",
    "view-upper",
    "view-lower",
    "fit-selection",
    "isolate",
    "gingiva",
  ]);
  const doctorToolbarSource =
    experienceMode === "doctor"
      ? [...toolbar.primary, ...toolbar.more].filter((item) => doctorPrimaryToolIds.has(item.id))
      : toolbar.primary;
  const toolbarTools = doctorToolbarSource.map((item) => ({
    id: item.id,
    label: item.label,
    available: item.executable,
    reason: item.reason,
    shortcut: item.shortcut,
    active: item.active,
    availability: item.availability,
  }));
  const toolbarMore = (
    experienceMode === "doctor"
      ? [...toolbar.primary, ...toolbar.more].filter((item) => !doctorPrimaryToolIds.has(item.id))
      : toolbar.more
  ).map((item) => ({
    id: item.id,
    label: item.label,
    available: item.executable,
    reason: item.reason,
    shortcut: item.shortcut,
    active: item.active,
    availability: item.availability,
  }));
  const toolbarWithheld = toolbar.withheld.map((item) => ({
    id: item.id,
    label: item.label,
    reason: item.reason,
    availability: item.availability === "available" ? ("unavailable" as const) : item.availability,
  }));
  const inlineError = dedupeNotice(feedback.whatHappened, error);
  const transientNotice = dedupeNotice(feedback.whatHappened, dedupeNotice(inlineError, exportMessage));
  const segmentationPresentation = buildSegmentationReviewPresentation({
    segmentation: archUploads[reviewArch].intake?.segmentation ?? null,
    sourceSha: segmentationSourceSha(archUploads[reviewArch].intake),
    preparedSha: segmentationPreparedSha(archUploads[reviewArch].intake),
    selectedInstanceId: fv04SelectedInstanceId,
    environmentBlocked: segmentationEnvironmentBlocked(
      archUploads[reviewArch].intake?.segmentation ?? null,
      segmentationReview.kind,
    ),
  });
  const analysisWorkspace = workspace === "analysis";
  const inspectorIsMinimized = analysisWorkspace
    ? !segmentationPresentation.selectedId
    : inspectorMinimized;
  const segmentationReviewControls = {
    arch: reviewArch,
    toothIdentity,
    segmentation: archUploads[reviewArch].intake?.segmentation ?? null,
    sourceSha: segmentationSourceSha(archUploads[reviewArch].intake),
    preparedSha: segmentationPreparedSha(archUploads[reviewArch].intake),
    selectedInstanceId: fv04SelectedInstanceId,
    presentationGingiva: showGingiva,
    disabled: isBusy,
    environmentBlocked: segmentationPresentation.state === "ENVIRONMENT_BLOCKED",
    runtimeBlocker: segmentationReview.runtimeBlocker,
    onArch: setReviewArch,
    onSelectInstance: setFv04SelectedInstanceId,
    onPresentationGingiva: setShowGingiva,
    onFocusSelection: (instanceId: string) => {
      const tooth = reviewTeeth.find(
        (item) =>
          String(item.instanceId) === instanceId ||
          item.toothRef === `${reviewArch}:instance:${instanceId}` ||
          item.toothRef === `instance:${instanceId}`,
      );
      const key = tooth
        ? toothReviewLabel(tooth).toothRef
        : `${reviewArch}:instance:${instanceId}`;
      if (tooth) handleSelectTooth(key);
      issueCamera({ type: "fit-selection", keys: [key] });
    },
    onReview: (request: SegmentationReviewRequest) => {
      void handleSegmentationReview(reviewArch, request);
    },
  };

  const setupVersionLabel = reviewBundle.treatmentSetup?.version_id
    ? `Setup ${String(reviewBundle.treatmentSetup.version_id).slice(0, 8)}`
    : reviewBundle.versionId
      ? `Session ${String(reviewBundle.versionId).slice(0, 8)}`
      : null;
  const stagingRelationshipNote = treatmentAvailable
    ? "FINAL TARGET → generated staging (linear progress interpolation · not clinically optimized)"
    : null;
  const stagingFreshness =
    reviewBundle.smartStaging?.meta?.freshness ?? reviewBundle.smartStaging?.freshness ?? null;
  const stagingHistoryVersions = (reviewBundle.smartStaging?.versions ?? [])
    .slice(-8)
    .map((entry, index) => {
      const row = entry as {
        staging_version_id?: string;
        change_summary?: string;
        created_at?: string;
        author_source?: string;
      };
      return {
        id: row.staging_version_id ?? `staging-v-${index}`,
        summary: row.change_summary ?? row.author_source ?? "Staging version",
        when: row.created_at,
      };
    });
  const geometricContactSummary = activeReviewStage
    ? `Overlap ${activeReviewStage.collisionCount ?? 0} · Contact ${activeReviewStage.contactCount ?? 0} · Clearance flags ${activeReviewStage.proximityCount ?? 0}`
    : null;

  const shellClassName = [
    `is-workspace-${workspace}`,
    workspaceShellClassNames({
      toolRailMode,
      inspectorMode: inspectorIsMinimized ? "collapsed" : inspectorMode,
      timelineMode: showStageTimeline ? timelineMode : "hidden",
    }),
    presentationLabels.length > 0 ? "is-dental-cad-desk" : "",
    workspace === "treatment-setup" ? "is-treatment-setup-cad" : "",
    experienceMode === "doctor" ? "is-doctor-mode" : "is-technical-mode",
  ]
    .filter(Boolean)
    .join(" ");

  const doctorSegmentWorkspace =
    experienceMode === "doctor" &&
    (workspace === "analysis" || workspace === "case-intake");

  // Isolated scan/demo entry. It never accepts the case or opens a treatment session.
  if (demoWorkspace) {
    return (
      <CadTooltipProvider>
        <DemoWorkspace
          caseId={demoCaseId || DEMO_WORKSPACE_CASE_ID}
          onExit={() => {
            window.location.hash = "";
          }}
        />
      </CadTooltipProvider>
    );
  }

  // SCREEN 1 — Create Case is a distinct product surface (no CAD chrome).
  if (!activeCase) {
    return (
      <CadTooltipProvider>
        <CreateCaseScreen
          isBusy={isBusy}
          errorMessage={error}
          onSubmit={(input) => void handleSubmitCreateCase(input)}
          onOpenExistingCase={handleOpenSavedCase}
        />
        {import.meta.env.MODE === "test" ? (
          <button
            className="production-test-hook"
            aria-label="Load engineering demo"
            onClick={() => void handleLoadEngineeringDemo()}
          />
        ) : null}
        {loadingPresentation ? (
          <CaseLoadingOverlay
            presentation={loadingPresentation}
            compact={false}
            onCancel={undefined}
          />
        ) : null}
      </CadTooltipProvider>
    );
  }

  const reconstructionRebuilt =
    reconstructionPhase === "REBUILT" ||
    reconstructionPhase === "REBUILT_WITHOUT_BASE" ||
    reconstructionPhase === "VERIFY";

  let segmentationToolContext: SegmentationToolContext = "view";
  if (reconstructionBusy || reconstructionPhase === "REBUILDING" || reconstructionPhase === "BASE_BUILDING") {
    segmentationToolContext = "rebuild";
  } else if (
    (segmentationActiveTool === "sculpt" || segmentationActiveTool === "smooth" || boundaryEditActive) &&
    selectedTooth
  ) {
    segmentationToolContext = "boundary";
  } else if (selectedTooth) {
    segmentationToolContext = "tooth";
  }

  if (doctorSegmentWorkspace) {
    // Only a result bound to the current scans counts; a stale result never unlocks Rebuild Scans.
    const hasSegmentation = segmentationIsCurrent;
    const segmentationView = autoSegmentation.view;
    const segmentationDone = segmentationComplete && segmentationView.canContinue;

    const reconstructionView = autoReconstruction.view;

    const resetSegmentTools = () => {
      setSegmentationActiveTool("select");
      setActiveEditTool(null);
      setExtrudePanelOpen(false);
      setBoundaryEditActive(false);
    };

    const advanceSegmentationSubstep = () => {
      const next = nextSegmentStep(segmentationSubstep);
      if (!next) {
        if (segmentationSubstep === "verify") void openAutomaticTreatmentWorkspace();
        return;
      }
      if (next === "auto-segmentation" && !bothArchesValid) {
        setError("Upper and Lower scans must be ready before segmentation.");
        return;
      }
      // Next stays disabled until the current step is complete; never advance on a stale result.
      if (next === "reconstruction" && !segmentationDone) return;
      if (next === "verify" && !segmentationDone) return;
      if (next === "verify" && processMode === "manual" && !rebuildComplete) return;
      if (next === "verify" && processMode === "automatic") {
        handleClearSelection();
        void openAutomaticTreatmentWorkspace();
        return;
      }
      if (next === "verify") handleClearSelection();
      setSegmentationSubstep(next);
      resetSegmentTools();
    };

    // Generate treatment plan on Verify: re-read the accepted state from the server, prepare
    // the plan from it (loader over the accepted teeth), then open Screen 3 on Stage 0.
    // No segmentation or rebuild runs here.
    const retreatSegmentationSubstep = () => {
      const previous = previousSegmentStep(segmentationSubstep);
      if (!previous) {
        beginCreateCaseSurface();
        return;
      }
      setSegmentationSubstep(previous);
      resetSegmentTools();
    };

    const selectSegmentationSubstep = (id: SegmentWorkspaceStepId) => {
      const step = coerceSegmentStep(id);
      if ((step === "reconstruction" || step === "verify") && !segmentationComplete) {
        // Segmentation is run (or restored) on its own step.
        setSegmentationSubstep("auto-segmentation");
        return;
      }
      if (step === "verify" && processMode === "manual" && !rebuildComplete) {
        // Rebuild is run (or restored) on its own step before Verify opens.
        setSegmentationSubstep("reconstruction");
        return;
      }
      setSegmentationSubstep(step);
      resetSegmentTools();
    };

    const prepBusy =
      isBusy ||
      preparationJob?.job.state === "queued" ||
      preparationJob?.job.state === "running" ||
      segmentationJob?.job.state === "queued" ||
      segmentationJob?.job.state === "running" ||
      reconstructionBusy ||
      reconstructionPhase === "REBUILDING" ||
      reconstructionPhase === "BASE_BUILDING";
    const scansReady = bothArchesPresent(displayScanBuffers);
    const scanLoadError = scanLoadState === "SCAN_LOAD_ERROR" && !scansReady;
    const scansLoading =
      !scansReady &&
      !scanLoadError &&
      (scanLoadState === "LOADING_SCANS" || Boolean(activeCase));

    // Camera inspection stays available; geometry edits and Next wait for both arches.
    const autoPrepView = presentAutoScanPreparation({
      status: autoScanPrep.status,
      requestError: autoScanPrep.requestError,
      showCompletion: autoScanPrep.showCompletion,
      currentSourceShas: autoPrepSourceShas,
      awaitingDisplay: autoScanPrep.awaitingDisplay,
    });
    // Prepare Scans is complete when both arches are prepared for the current uploads (automatic,
    // reused or manual), whichever step is open.
    const prepCompleteForRail = autoPrepRailComplete(autoScanPrep.status, autoPrepSourceShas);
    const autoPrepLocked = autoPrepEnabled && autoPrepView.toolsLocked;
    // Both arches automatically prepared: the eight tools show completion and stay read-only.
    const autoPrepCompleted = autoPrepEnabled && autoPrepView.toolsCompleted;
    const editToolsBlocked = autoPrepLocked || autoPrepCompleted;
    const completedSteps = completedSegmentSteps({
      prepared: prepCompleteForRail,
      segmented: segmentationDone,
      rebuilt: rebuildComplete,
      accepted: verifyReviewState?.state === "accepted",
    });
    const preparationJourneyRows: AutomatedJourneyRow[] = autoPrepView.arches.map((row) => ({
      id: row.arch,
      label: row.arch === "upper" ? "Upper scan" : "Lower scan",
      state:
        !autoScanPrep.status
          ? "waiting"
          : row.state === "prepared"
            ? "done"
            : row.state === "failed"
              ? "failed"
              : row.state === "preparing"
                ? "running"
                : "waiting",
    }));
    const segmentationJourneyRows: AutomatedJourneyRow[] = segmentationView.rows.map((row) => ({
      id: row.id,
      label: row.text,
      state: row.state,
    }));
    const reconstructionJourneyRows: AutomatedJourneyRow[] = reconstructionView.rows.map((row) => ({
      id: row.id,
      label: row.text,
      state: row.state,
    }));
    const journeyFailed =
      (segmentationSubstep === "edit-scans" && autoPrepView.canRetry) ||
      (segmentationSubstep === "auto-segmentation" && segmentationView.failed) ||
      (segmentationSubstep === "reconstruction" && reconstructionView.failed);
    const journeyDetail =
      segmentationSubstep === "edit-scans"
        ? scansLoading
          ? SCAN_LOADING_MESSAGE
          : autoPrepView.detail ??
            autoPrepView.statusLine ??
            autoPrepView.headline ??
            "Preparing both scans"
        : segmentationSubstep === "auto-segmentation"
          ? segmentationView.detail ??
            segmentationView.statusLine ??
            "Separating teeth and identifying each arch"
          : segmentationSubstep === "reconstruction"
            ? reconstructionView.detail ??
              reconstructionView.statusLine ??
              "Rebuilding each arch from the current segmentation"
            : "Review the tooth identities before accepting the case.";
    const journeyRows =
      segmentationSubstep === "edit-scans"
        ? preparationJourneyRows
        : segmentationSubstep === "auto-segmentation"
          ? segmentationJourneyRows
          : segmentationSubstep === "reconstruction"
            ? reconstructionJourneyRows
            : [
                { id: "upper", label: "Upper arch", state: "done" as const },
                { id: "lower", label: "Lower arch", state: "done" as const },
              ];
    const automatedJourney =
      !screen2PreviewOnly &&
      automaticFlowCaseId === activeCase?.id &&
      processMode === "automatic" &&
      experienceMode === "doctor"
        ? {
            activeStepId: segmentationSubstep,
            completedSteps,
            detail: journeyDetail,
            rows: journeyRows,
            failed: journeyFailed,
            progress: segmentationSubstep === "edit-scans" ? autoPrepView.progress : null,
            indeterminate:
              segmentationSubstep === "auto-segmentation" ||
              segmentationSubstep === "reconstruction",
            onRetry:
              segmentationSubstep === "edit-scans" && autoPrepView.canRetry
                ? autoScanPrep.retry
                : undefined,
            retryLabel: "Retry preparation",
            failureDetail:
              segmentationSubstep === "edit-scans"
                ? autoPrepView.detail
                : segmentationSubstep === "auto-segmentation"
                  ? segmentationView.detail
                  : reconstructionView.detail,
          }
        : null;
    const preparedEdgeSources = autoPrepEnabled
      ? {
          upper: autoPrepView.arches.find((row) => row.arch === "upper")?.state === "prepared" &&
            autoScanPrep.status?.arches.upper?.origin === "automatic" &&
            !autoScanPrep.status?.arches.upper?.manually_modified
            ? originalScanBuffers.upper ?? null
            : null,
          lower: autoPrepView.arches.find((row) => row.arch === "lower")?.state === "prepared" &&
            autoScanPrep.status?.arches.lower?.origin === "automatic" &&
            !autoScanPrep.status?.arches.lower?.manually_modified
            ? originalScanBuffers.lower ?? null
            : null,
        }
      : null;

    // Automatic segmentation reports itself through its own loader (no generic strip).
    const segmentingBusy = segmentationSubstep === "auto-segmentation" && segmentationView.busy;

    const reconstructingBusy =
      reconstructionBusy ||
      reconstructionPhase === "REBUILDING" ||
      reconstructionPhase === "BASE_BUILDING";

    const runPrepArch = (arch: Arch, request: PreparationRequest) => {
      void handlePrepare(arch, request);
    };

    const runPrepBoth = (request: PreparationRequest) => {
      const arches: Arch[] = bothArchesValid
        ? ["upper", "lower"]
        : archUploads.upper.state === "valid"
          ? ["upper"]
          : archUploads.lower.state === "valid"
            ? ["lower"]
            : [];
      if (arches.length === 0) {
        setError("Upload Upper and Lower scans before editing.");
        return;
      }
      void (async () => {
        for (const arch of arches) {
          await handlePrepare(arch, request);
        }
      })();
    };

    const brushRadius = Math.max(0.6, segmentBrushSize * 0.55);

    const applyLocalBrush = (
      arch: Arch,
      operation: "smooth" | "sculpt" | "pinch",
      point: [number, number, number],
      normal: [number, number, number],
    ) => {
      if (operation === "smooth") {
        runPrepArch(arch, {
          action: "apply",
          operation: "smooth",
          parameters: {
            iterations: 3,
            lambda: 0.35,
            center: point,
            radius: brushRadius,
          },
        });
        return;
      }
      runPrepArch(arch, {
        action: "apply",
        operation,
        parameters: {
          mode: operation,
          center: point,
          radius: brushRadius,
          strength: operation === "pinch" ? 0.12 : 0.18,
          direction: normal,
        },
      });
    };

    // Segmentation shows the prepared scans until an arch is segmented, then that arch's real
    // segmented teeth in its own scan context while the other arch keeps its prepared scan.
    const segmentationStep = segmentationSubstep === "auto-segmentation";
    const archContextReady = (arch: Arch) =>
      !verifyBaseEligible.includes(arch) || Boolean(verifyBaseBuffers[arch]);
    const segPhase = segmentationView.phase;
    const fullSegmentationShown =
      hasSegmentation &&
      segmentationContextShown &&
      (segPhase === "preparing_review" || segPhase === "complete" || segPhase === "ready");
    const partialSegmentationArches: Arch[] =
      segmentationStep &&
      (segPhase === "segmenting" || segPhase === "identifying") &&
      partialSegmentationStage &&
      partialSegmentation
        ? RECON_ARCHES.filter((arch) => Boolean(partialSegmentation.diagnostics[arch]) && archContextReady(arch))
        : [];
    const segmentedArchesShown: Arch[] = segmentationStep
      ? fullSegmentationShown
        ? ["upper", "lower"]
        : partialSegmentationArches
      : hasSegmentation
        ? ["upper", "lower"]
        : [];
    const showingPartialSegmentation = segmentationStep && !fullSegmentationShown && segmentedArchesShown.length > 0;
    const holdScanView = segmentationStep && segmentedArchesShown.length === 0;
    const pendingScanArches: Arch[] | null =
      showingPartialSegmentation && segmentedArchesShown.length === 1
        ? RECON_ARCHES.filter((arch) => !segmentedArchesShown.includes(arch))
        : null;
    const scanPrimaryForEdit =
      segmentationSubstep === "edit-scans" ||
      holdScanView ||
      (!hasSegmentation && segmentedArchesShown.length === 0);

    const surfacePickEnabled =
      !(segmentationSubstep === "edit-scans" && editToolsBlocked) &&
      (activeEditTool === "sculpt" ||
        activeEditTool === "pinch" ||
        activeEditTool === "smooth");

    const handleSurfacePick = (hit: {
      point: [number, number, number];
      sourcePoint: [number, number, number];
      normal: [number, number, number];
      arch: "upper" | "lower";
    }) => {
      if (segmentationSubstep === "edit-scans") {
        if (editToolsBlocked) return;
        if (activeEditTool === "smooth" || activeEditTool === "sculpt" || activeEditTool === "pinch") {
          applyLocalBrush(hit.arch, activeEditTool, hit.point, hit.normal);
        }
        return;
      }
    };

    const commitExtrude = (mode: "preview" | "apply") => {
      // Always apply derived geometry so the viewport updates; Cancel undoes the session.
      void mode;
      runPrepArch(extrudeArch, {
        action: "apply",
        operation: "extrude_base",
        parameters: {
          arch: extrudeArch,
          base_height: extrudeLengthMm,
          attach_to_observed: true,
        },
      });
      setExtrudeSessionDirty(true);
    };

    const closeExtrudePanel = (opts?: { undo?: boolean }) => {
      if (opts?.undo && extrudeSessionDirty) {
        void handlePrepare(extrudeArch, { action: "undo" });
      }
      setExtrudePanelOpen(false);
      setExtrudeSessionDirty(false);
      setActiveEditTool(null);
    };

    const archVisibility: ArchVisibility =
      archMode !== "both" ? archMode : archVisibilityFrom(showUpper, showLower);
    // Visibility only (no geometry work); the camera moves only when the current occlusal view
    // would otherwise look at the hidden arch.
    const applyArchVisibility = (value: ArchVisibility) => {
      setArchMode(value);
      setShowUpper(value !== "lower");
      setShowLower(value !== "upper");
      const view = archSelectionCamera(doctorViewId, value);
      if (view) {
        setDoctorViewId(view);
        issueCamera({ type: "preset", preset: doctorViewCamera(view).preset });
      }
    };

    const handleViewCubeSelect = (view: DoctorViewId | "home") => {
      const target: DoctorViewId = view === "home" ? "front" : view;
      const camera = doctorViewCamera(target);
      setDoctorViewId(target);
      setArchMode(camera.archMode);
      setShowUpper(camera.archMode !== "lower");
      setShowLower(camera.archMode !== "upper");
      issueCamera({ type: "preset", preset: camera.preset });
    };

    const reviewBusy = segmentationSubstep === "verify" && (verifyReview.loading || verifyReview.saving);
    const processingMessage = reviewBusy
        ? verifyReview.saving
          ? "Saving the review"
          : "Loading the review"
        : reconstructingBusy
          ? reconstructionMessage ?? "Reconstructing model…"
          : null;

    void reconstructionRebuilt;
    void segmentationToolContext;

    const verifyStep = segmentationSubstep === "verify";
    const viewerLabelMode = resolveViewerLabelMode(professionalSettings.labels, verifyStep);
    const selectedReviewTooth =
      verifyStep && selectedTooth
        ? verifyReviewState?.teeth.find((tooth) => tooth.tooth_instance_id === selectedTooth) ?? null
        : null;
    const decideTooth = (toothInstanceId: string, decision: Parameters<typeof verifyReview.decide>[1], fdi?: number) => {
      void verifyReview.decide(toothInstanceId, decision, fdi ?? null);
    };
    const verifyToolsNode = verifyStep ? (
      <VerifyTeethTools
        review={verifyReviewState}
        selectedTooth={selectedReviewTooth}
        busy={verifyReview.saving}
        error={verifyReview.error}
        onFit={() => issueCamera({ type: "fit-case" })}
        onIsolate={() => setIsolateSelectedTooth((value) => !value)}
        isolateActive={isolateSelectedTooth}
        onConfirm={(id) => decideTooth(id, "doctor_confirmed")}
        onSetNumber={(id, fdi) => decideTooth(id, "doctor_override", fdi)}
        onMarkMissing={(id) => decideTooth(id, "missing")}
        onUndo={(id) => decideTooth(id, "undo")}
        reviewRequired={processMode === "automatic" && verifyReviewState?.state !== "accepted"}
      />
    ) : null;
    const numberingPanelNode = verifyStep ? (
      <ToothNumberingPanel
        review={verifyReviewState}
        selectedKey={selectedTooth}
        showDetails={true}
        busy={verifyReview.saving || verifyReview.loading}
        absentFdi={verifyReviewState?.absent_fdi}
        onSetMissingFdi={(arch, fdi, action, confirmToothInstanceIds) =>
          verifyReview.setMissingFdi(arch, fdi, action, confirmToothInstanceIds)
        }
        confirmationError={verifyReview.error}
        segmentationByArch={pipelineDiagnostic?.segmentation_by_arch}
        limitation={
          pipelineDiagnostic?.notes?.find((note) => note.startsWith("Imported segmentation.")) ??
          null
        }
        onSelect={(toothRef) => handleSelectTooth(toothRef)}
        onInspect={(toothRef) => {
          handleSelectTooth(toothRef);
          setIsolateSelectedTooth(true);
        }}
        onAccept={() => void verifyReview.accept()}
      />
    ) : null;

    // Verify Teeth keeps the Rebuild Scans composition: same rebuilt teeth, rebuilt base,
    // materials and framing, so entering Verify changes only the review overlays.
    const verifyStageForViewer = holdScanView
      ? null
      : showingPartialSegmentation
        ? partialSegmentationStage
        : segmentationStep
          ? // Segmentation: the real segmented teeth exactly as segmentation produced them.
            clinicalReviewStage ?? activeReviewStage
          : segmentationSubstep === "reconstruction" || verifyStep
            ? // Rebuild Scans / Verify: rebuilt arches show their refined cervical transitions
              // (PRESENTATION_ONLY, matched by tooth_ref); other arches stay as segmented.
              rebuildReviewStage ?? activeReviewStage
            : activeReviewStage;
    // Segmentation: the doctor's own prepared scans (R14.3) as context behind the segmented teeth —
    // real scan geometry, PRESENTATION_ONLY, never synthetic. Rebuild Scans and Verify swap in the
    // arch's rebuilt scan once that arch is ready and gated; until then it keeps its prepared base.
    const reconstructionStep = segmentationSubstep === "reconstruction" || verifyStep;
    const contextualSegmentView =
      usesSegmentReviewPresentation(segmentationSubstep) &&
      segmentedArchesShown.length > 0 &&
      !holdScanView;
    const contextBaseArchList = contextualSegmentView
      ? verifyBaseEligible.filter(
          (arch) => segmentedArchesShown.includes(arch) && Boolean(verifyBaseBuffers[arch]),
        )
      : [];
    const contextBase = (arch: Arch): ArrayBuffer =>
      (reconstructionStep ? rebuiltByArch[arch]?.buffer : undefined) ?? verifyBaseBuffers[arch]!;
    const presentationBaseShown = showPresentationBase && !verifyStep;
    // One scene graph per real input change: hover, selection and arch visibility re-render App
    // but must never rebuild the viewer scene (StageViewer rebuilds when this identity changes).
    const verifySceneGraph = memoizeByDeps(
      viewerSceneGraphMemo,
      [
        holdScanView,
        canShowScene,
        verifyStageForViewer,
        workspace,
        displayScanBuffers,
        sceneLayers,
        reconstructionGingiva,
        reconstructionBases,
        presentationBaseShown,
        contextBaseArchList.join(","),
        verifyBaseBuffers.upper,
        verifyBaseBuffers.lower,
        rebuiltByArch.upper?.buffer,
        rebuiltByArch.lower?.buffer,
        reconstructionStep,
        sceneGraph,
      ],
      () => {
        if (holdScanView) {
          return resolveWorkspaceSceneGraph({
            workspace,
            activeReviewStage: null,
            originalScans: displayScanBuffers,
            layers: sceneLayers,
          });
        }
        if (!canShowScene || !verifyStageForViewer) return sceneGraph;
        const preparedPresentationScans = contextBaseArchList.length
          ? Object.fromEntries(contextBaseArchList.map((arch) => [arch, contextBase(arch)]))
          : undefined;
        const viewerLayers = contextBaseArchList.length
          ? { ...sceneLayers, "gingiva-base": { ...sceneLayers["gingiva-base"], visible: true } }
          : sceneLayers;
        return resolveWorkspaceSceneGraph({
          workspace,
          activeReviewStage: verifyStageForViewer,
          originalScans: displayScanBuffers,
          layers: viewerLayers,
          realGingiva: reconstructionGingiva.length ? reconstructionGingiva : undefined,
          presentationBases: reconstructionBases.length ? reconstructionBases : undefined,
          showPresentationBase: presentationBaseShown,
          preparedPresentationScans,
          showPreparedPresentationBase: Boolean(preparedPresentationScans),
          preparedBaseKeepsGingiva: false,
        });
      },
    );
    const viewerSceneGraph = verifySceneGraph ?? sceneGraph;

    const editScansViewport =
      scansReady && canShowScene && viewerSceneGraph ? (
        <StageViewer
          stage={verifyStageForViewer}
          sceneGraph={viewerSceneGraph}
          targetStage={null}
          selectedTooth={selectedTooth}
          multiSelectedTeeth={multiSelectedKeys}
          showUpper={showUpper}
          showLower={showLower}
          isolatedArch={isolatedArch}
          isolatedToothKey={isolatedToothKey}
          showOriginal={
            scanPrimaryForEdit || Boolean(pendingScanArches) || segmentationStep
          }
          scanPrimary={scanPrimaryForEdit}
          scanPrimaryArches={pendingScanArches}
          cameraFrameKey={
            professionalSettings.autoFit ? scanCameraFrameKey : (activeCase?.id ?? "default")
          }
          originalOpacity={
            scanPrimaryForEdit
              ? 1
              : contextualSegmentView
                ? 0.22
                : Math.max(originalOpacity, 0.34)
          }
          wireframe={professionalSettings.wireframe}
          selectionHighlight={professionalSettings.selectionOutline}
          verifyPresentationMode={verifyStep}
          reviewPresentation={contextualSegmentView}
          scanFraming={usesScanFraming(segmentationSubstep)}
          labeledSourceArches={labeledSourceForViewer(reconstructionPresentation, reconstructionPhase, null)}
          gingivaSurfaceMode={gingivaSurfaceMode}
          gingivaDesignProposals={persistedGingivaDesignProposals}
          showCervicalBoundaryCurves={contextualSegmentView}
          experienceMode="doctor"
          hiddenToothIds={hiddenToothIds}
          gizmoMode="translate"
          onGizmoMovement={handleGizmoMovement}
          transformEnabled={false}
          showTechnicalOverlays={false}
          showViewCube={professionalSettings.showViewCube}
          showGrid={professionalSettings.showGrid}
          showAxes={professionalSettings.showAxes}
          orbitSensitivity={professionalSettings.orbitSensitivity}
          renderQuality={professionalSettings.renderQuality}
          pauseRendering={
            planPreparation.state.phase === "running" ||
            autoSegmentation.view.busy ||
            autoReconstruction.view.busy
          }
          viewerBackground={professionalSettings.background}
          viewCubeMode="doctor"
          onViewCubeSelect={handleViewCubeSelect}
          preparedEdgeSources={segmentationSubstep === "edit-scans" ? preparedEdgeSources : null}
          onSelectTooth={handleSelectTooth}
          onRegionSelect={handleRegionSelect}
          onClearSelection={handleClearSelection}
          onHoverTooth={setHoveredToothKey}
          hoveredToothKey={hoveredToothKey}
          cameraCommand={cameraCommand}
          labelMode={viewerLabelMode}
          showBuiltinCameraTools={false}
          // Verify labels stay visible; numbers still come only from the review bound to this rebuild.
          presentationLabelsByKey={verifyStep ? verifyLabelText : undefined}
          toothLabelStates={verifyLabelStates}
          surfaceLabels={viewerLabelMode !== "off"}
          onFit={() => undefined}
          onReset={() => undefined}
          fv04Instances={[]}
          onFv04Pick={undefined}
          iprSites={[]}
          iprFreshness={null}
          attachmentEditor={null}
          contextualToolbar={null}
          surfacePickEnabled={surfacePickEnabled}
          onSurfacePick={handleSurfacePick}
        />
      ) : (
        <ProductionEmptyState
          title={scanLoadError ? "Unable to load scans" : "Preparing scans…"}
          detail={
            scanLoadError
              ? SCAN_LOAD_ERROR_MESSAGE
              : "The uploaded Upper and Lower scans will appear here. No fixture or demo anatomy is used."
          }
          action={
            scanLoadError || error ? (
              <button
                type="button"
                className="secondary-button"
                data-testid="scan-load-return-create"
                onClick={() => beginCreateCaseSurface()}
              >
                Return to Create Case
              </button>
            ) : null
          }
        />
      );

    return (
      <CadTooltipProvider>
        <PostSegmentationDesk
          caseName={caseDisplayName(activeCase)}
          technicalMode={false}
          onRequestNewCase={requestNewCase}
          canUndo={undoStack.length > 0}
          canRedo={redoStack.length > 0}
          onUndo={() => void handleUndo()}
          onRedo={() => void handleRedo()}
          toolContext={segmentationToolContext}
          showUpper={showUpper}
          showLower={showLower}
          onToggleUpper={() => setShowUpper((value) => !value)}
          onToggleLower={() => setShowLower((value) => !value)}
          onFitAll={() => {
            setActiveEditTool("fit");
            issueCamera({ type: "fit-case" });
          }}
          reconstructionBusy={
            prepBusy ||
            segmentingBusy ||
            reconstructingBusy ||
            scansLoading ||
            reviewBusy ||
            planPreparation.state.phase === "running"
          }
          processingMessage={
            reviewBusy
              ? processingMessage
              : scansLoading
                ? SCAN_LOADING_MESSAGE
                : processingMessage
          }
          substep={segmentationSubstep}
          onTransportPrevious={retreatSegmentationSubstep}
          onTransportNext={advanceSegmentationSubstep}
          onSelectSubstep={selectSegmentationSubstep}
          nextDisabled={
            reconstructingBusy ||
            segmentingBusy ||
            scansLoading ||
            scanLoadError ||
            (verifyStep && processMode !== "automatic" && !canContinueToScreen3(verifyReviewState))
          }
          nextLabel={verifyStep ? "Generate treatment plan" : "Next"}
          planPreparation={
            verifyStep || planPreparation.view.visible
              ? {
                  view: planPreparation.view,
                  onRetry: () => {
                    if (processMode === "automatic" &&
                      segmentationSubstep === "auto-segmentation" &&
                      activeCase?.id && segmentationKey) {
                      void openAutomaticDraftTreatmentWorkspace(activeCase.id, segmentationKey);
                    } else {
                      void openAutomaticTreatmentWorkspace();
                    }
                  },
                }
              : null
          }
          automatedJourney={automatedJourney}
          identityPreview={
            activeCase && !demoWorkspace &&
            (verifyStep || (processMode === "manual" && segmentationDone && segmentationSubstep === "auto-segmentation"))
              ? <Phase3IdentityPreview
                  key={activeCase.id}
                  caseId={activeCase.id}
                  arches={RECON_ARCHES.filter((arch) => activeCase.meshes.some((mesh) => mesh.arch === arch))}
                />
              : null
          }
          activeEditTool={activeEditTool}
          onOrient={() => {
            setActiveEditTool("orient");
            setExtrudePanelOpen(false);
            runPrepBoth({
              action: "apply",
              operation: "orient",
              parameters: { method: "vertex_pca" },
            });
          }}
          onTrim={() => {
            setActiveEditTool("trim");
            setExtrudePanelOpen(false);
            runPrepBoth({
              action: "apply",
              operation: "trim",
              parameters: {
                region: "auto_inset",
                inset_fraction: 0.06,
                max_face_removal_fraction: 0.45,
                accept_needs_review: true,
              },
            });
          }}
          onExtrude={() => {
            setActiveEditTool("extrude");
            setExtrudePanelOpen(true);
            setExtrudeSessionDirty(false);
          }}
          onPinch={() => {
            setExtrudePanelOpen(false);
            setActiveEditTool("pinch");
          }}
          onSculpt={() => {
            setExtrudePanelOpen(false);
            setActiveEditTool("sculpt");
          }}
          onSmooth={() => {
            setExtrudePanelOpen(false);
            setActiveEditTool("smooth");
          }}
          onClean={() => {
            setExtrudePanelOpen(false);
            setActiveEditTool("clean");
            runPrepBoth({
              action: "apply",
              operation: "cleanup",
              parameters: {
                merge_duplicate_vertices: true,
                remove_degenerate_faces: true,
                remove_duplicate_faces: true,
                remove_invalid_components: true,
              },
            });
          }}
          editScansStatus={
            extrudePanelOpen
              ? "Choose Upper or Lower, set length, Preview, then Done."
              : activeEditTool
                ? `Prepare Scans · ${activeEditTool}`
                : "Orient, Trim, Extrude, Pinch, Sculpt, Smooth, Clean — then Fit when needed."
          }
          scanPreparation={
            autoPrepEnabled ? { view: autoPrepView, onRetry: autoScanPrep.retry } : null
          }
          archVisibility={archVisibility}
          onArchVisibility={applyArchVisibility}
          extrudePanel={
            extrudePanelOpen && !editToolsBlocked ? (
              <ExtrudePanel
                arch={extrudeArch}
                lengthMm={extrudeLengthMm}
                busy={prepBusy}
                onArchChange={setExtrudeArch}
                onLengthChange={setExtrudeLengthMm}
                onPreview={() => commitExtrude("preview")}
                onDone={() => {
                  commitExtrude("apply");
                  setExtrudePanelOpen(false);
                  setExtrudeSessionDirty(false);
                  setActiveEditTool(null);
                }}
                onCancel={() => closeExtrudePanel({ undo: true })}
              />
            ) : null
          }
          completedSteps={completedSteps}
          segmentation={{
            view: segmentationView,
            onRun: autoSegmentation.run,
            onRetry: autoSegmentation.retry,
            previewOnly: screen2PreviewOnly,
            onResumeProcessing: () => {
              const caseId = activeCase.id;
              void (async () => {
                // A saved, current plan can reopen directly. Rehydrating the large
                // segmentation payload first only repeats Screen 2 display work.
                const session = await probeFormat2Session(caseId);
                if (activeCaseIdRef.current !== caseId) return;
                clearScreen2PreviewOnlyCase(window.localStorage, caseId);
                setScreen2PreviewOnlyCaseId(null);
                if (session) {
                  setFormat2CaseId(caseId);
                  setWorkspace("treatment-setup");
                }
              })();
            },
            automatic:
              !screen2PreviewOnly &&
              processMode === "automatic" &&
              screen2StepSettled &&
              segmentationSubstep === "auto-segmentation",
          }}
          autoSegStatus={
            segmentationView.failed
              ? segmentationView.headline
              : segmentationDone
                ? AUTO_SEG_COPY.ready
                : screen2PreviewOnly
                  ? "Preview-only mode · automatic preparation and segmentation are paused. Resume processing to run them."
                : processMode === "automatic" && segmentationSubstep === "auto-segmentation"
                  ? AUTO_SEG_COPY.automatic
                  : segmentationView.canRun
                    ? AUTO_SEG_COPY.waiting
                    : null
          }
          autoSegDetails={segmentationRunDetails(pipelineDiagnostic)}
          segmentationReviewAlerts={
            segmentationAlerts?.caseId === activeCase?.id ? segmentationAlerts.messages : []
          }
          gingivaSurface={{
            mode: gingivaSurfaceMode,
            summary: gingivaDesignSummary,
            onModeChange: (mode) => void changeGingivaSurfaceMode(mode),
            baseSummary: scanBaseDesignSummary,
            baseLoading: scanBaseDesignLoading,
            baseVisible: scanBaseDesignVisible,
            baseEdgeProfileMm: scanBaseEdgeProfileMm,
            onBaseEdgeProfileChange: setScanBaseEdgeProfileMm,
            onGenerateBase: (edgeProfileMm) => void generateScanBaseDesignPreview(edgeProfileMm),
            onToggleBasePreview: () => setScanBaseDesignVisible((visible) => !visible),
          }}
          reconstruction={{
            view: reconstructionView,
            arches: RECON_ARCHES.map((arch) => ({
              arch,
              state: autoReconstruction.state.arches[arch].state,
              summary: archSummary(autoReconstruction.state, arch),
              validation: autoReconstruction.state.arches[arch].validation,
              pipelineVersion: autoReconstruction.state.arches[arch].pipelineVersion,
              reviewStatus: autoReconstruction.state.arches[arch].reviewStatus,
            })),
            status: rebuildComplete
              ? AUTO_RECON_COPY.ready
              : processMode === "automatic" &&
                  screen2StepSettled &&
                  segmentationSubstep === "reconstruction"
                ? AUTO_RECON_COPY.automatic
              : reconstructionView.canRun
                ? AUTO_RECON_COPY.waiting
                : RECON_ARCHES.map((arch) => archSummary(autoReconstruction.state, arch)).join(" "),
            onRun: autoReconstruction.run,
            onRetry: autoReconstruction.retry,
            automatic:
              !screen2PreviewOnly &&
              processMode === "automatic" &&
              screen2StepSettled &&
              segmentationSubstep === "reconstruction",
          }}
          verifyTools={verifyToolsNode}
          numberingPanel={numberingPanelNode}
          viewport={
            <div
              data-testid="screen2-scan-continuity"
              data-scan-load-state={scanLoadState}
              data-has-upper={displayScanBuffers.upper ? "true" : "false"}
              data-has-lower={displayScanBuffers.lower ? "true" : "false"}
              data-scans-ready={scansReady ? "true" : "false"}
              data-active-case-id={activeCase.id}
              data-cervical-presentation-teeth={
                verifyStageForViewer && clinicalReviewStage
                  ? verifyStageForViewer.teeth.filter(
                      (tooth, index) => tooth !== clinicalReviewStage.teeth[index],
                    ).length
                  : 0
              }
              data-upper-artifact={archUploads.upper.intake?.sha256 ?? ""}
              data-lower-artifact={archUploads.lower.intake?.sha256 ?? ""}
              data-verify-gate={verifyGateProblem ?? "pass"}
              data-verify-handoff={
                verifyHandoff
                  ? RECON_ARCHES.map(
                      (arch) =>
                        `${arch}:${verifyHandoff.arches[arch].rebuiltMeshSha256.slice(0, 12)}:${verifyHandoff.arches[arch].validationFindings.length}`,
                    ).join(";")
                  : ""
              }
              data-identity-verified={verifyHandoff?.identityCounts.verified ?? 0}
              data-identity-review={verifyHandoff?.identityCounts.requires_review ?? 0}
              data-verify-review={verifyReviewState?.state ?? "none"}
              style={{ width: "100%", height: "100%", minHeight: 0 }}
            >
              {editScansViewport}
            </div>
          }
        />
        {error && doctorSegmentWorkspace ? (
          <div className="cad-seg-error-toast" data-testid="segment-workspace-error" role="alert">
            {error}
          </div>
        ) : null}
        {/* Segment workspace uses restrained viewport processing — never the branded toast overlay. */}
        <ConfirmDialog
          open={confirmNewCaseOpen}
          title="Start another case?"
          message="The current case stays in the session until you create a new one. Unsaved viewport edits may be cleared."
          confirmLabel="Create new case"
          cancelLabel="Cancel"
          onCancel={() => setConfirmNewCaseOpen(false)}
          onConfirm={() => {
            setConfirmNewCaseOpen(false);
            beginCreateCaseSurface();
          }}
        />
      </CadTooltipProvider>
    );
  }

  // SCREEN 3 — format-2 Movement + Staging workspace (legacy treatment shell below stays for legacy cases).
  if (
    shouldMountScreen3({
      workspace,
      activeCaseId: activeCase.id,
      screen2AcceptedCurrent,
      automaticPlanningHandoffCurrent,
      format2CaseId,
    })
  ) {
    const screen3CaseId = activeCase.id;
    const screen3PresentationBases = scanBaseDesignVisible
      ? Object.fromEntries(
          (["upper", "lower"] as const).flatMap((arch) => {
            const proposal = scanBaseDesignByArch[arch];
            if (
              !proposal ||
              proposal.case_id !== screen3CaseId ||
              proposal.source_sha256 !== archUploads[arch].intake?.sha256 ||
              proposal.geometry_class !== "PRESENTATION_ONLY_DERIVED_GEOMETRY" ||
              proposal.clinical_geometry ||
              !proposal.requires_review ||
              !proposal.gates_all_pass
            ) {
              return [];
            }
            return [[arch, { arch, vertices: proposal.vertices, faces: proposal.faces }]];
          }),
        )
      : {};
    return (
      <CadTooltipProvider>
        <Screen3Workspace
          key={screen3CaseId}
          caseId={screen3CaseId}
          caseLabel={caseDisplayName(activeCase)}
          acceptedReview={screen2AcceptedCurrent ? screen2Accepted : null}
          automaticPlanning={automaticPlanningHandoffCurrent}
          identitySummary={toothIdentity}
          presentationBases={screen3PresentationBases}
          onOpenSettings={() => setSettingsOpen(true)}
          settingsOpen={settingsOpen}
          onSettingsOpenChange={setSettingsOpen}
          loadAcceptedReview={() => api.getAcceptedVerifyReview(screen3CaseId)}
          onSessionLoaded={setFormat2CaseId}
          onBack={() => setWorkspace("analysis")}
          onNewCase={requestNewCase}
        />
        <ConfirmDialog
          open={confirmNewCaseOpen}
          title="Start another case?"
          message="The current case stays on the server. The treatment plan is saved there and reopens with the case."
          confirmLabel="Create new case"
          cancelLabel="Cancel"
          onCancel={() => setConfirmNewCaseOpen(false)}
          onConfirm={() => {
            setConfirmNewCaseOpen(false);
            beginCreateCaseSurface();
          }}
        />
      </CadTooltipProvider>
    );
  }

  return (
    <CadTooltipProvider>
    <AppShell>
      <WorkflowHeader>
        <div className="cad-brand">
          <img src="/assets/AS-logo-wordmark.png" alt="Aligner Studio" />
        </div>
        <div className={`cad-case-identity${isScanWorkspace(workspace) ? " is-prominent" : ""}`}>
          <span className="eyebrow">Active case</span>
          <strong data-testid="active-case-label">{caseDisplayName(activeCase)}</strong>
          {activeCase?.id && experienceMode === "technical" ? (
            <small className="cad-case-id" data-testid="header-case-id" title={activeCase.id}>
              {activeCase.id.slice(0, 8)}
            </small>
          ) : null}
        </div>
        <nav className="cad-workflow-nav" aria-label="Clinical CAD workflow">
          {workflowSteps.map((step, index) => {
            const id = step.id;
            const stepLabel =
              experienceMode === "doctor" ? workflowDoctorLabel(id) : step.label;
            const environmentBlocked =
              id === "analysis" &&
              segmentationReview.kind === "blocked_by_environment" &&
              !segmentationPresentation.hasCandidate;
            const locked = !step.navigationAllowed;
            const mark = step.satisfied ? "✓" : locked ? "·" : String(index + 1);
            const lockHint =
              id === "treatment-setup" && locked
                ? "Review segmentation first"
                : locked && (id === "staging" || id === "refinement" || id === "validation" || id === "production")
                  ? "Create setup first"
                  : locked
                    ? (step.reason ?? "Complete earlier steps first")
                    : null;
            return (
              <button
                className={`cad-workflow-step is-${step.state} ${step.current ? "is-current" : ""}${environmentBlocked ? " is-environment-blocked" : ""}${locked ? " is-locked" : ""}`}
                key={id}
                type="button"
                data-testid={`workflow-step-${id}`}
                data-step-visual={environmentBlocked ? "environment" : locked ? "locked" : step.state}
                data-workflow-state={step.state}
                data-navigation={step.navigationAllowed ? "allowed" : "explain"}
                data-locked={locked ? "true" : "false"}
                onClick={() => openWorkflowStep(id)}
                aria-current={step.current ? "step" : undefined}
                title={
                  environmentBlocked
                    ? "Segmentation unavailable"
                    : lockHint
                      ? `${stepLabel} · ${lockHint}`
                      : (step.reason ?? stepLabel)
                }
              >
                <span>{mark}</span>
                {stepLabel}
              </button>
            );
          })}
        </nav>
        <div className="cad-environment">
          {nextAction?.showInHeader && (!isScanWorkspace(workspace) || scanActionLabel) ? (
            <button
              type="button"
              className="primary-button"
              data-testid="header-next-action"
              data-next-action={nextAction.id}
              data-scan-phase={isScanWorkspace(workspace) ? scanPhase.phase : undefined}
              title={nextAction.reason}
              onClick={() => handleNextAction(nextAction)}
            >
              {isScanWorkspace(workspace) ? scanActionLabel : nextAction.label}
            </button>
          ) : null}
          <ProcessModeSwitch />
          <button
            type="button"
            className="secondary-button experience-mode-header-toggle"
            data-testid="experience-mode-toggle"
            onClick={toggleExperienceMode}
            title={
              experienceMode === "doctor"
                ? "Show technical details"
                : "Return to doctor clinical view"
            }
          >
            {experienceMode === "doctor" ? "Technical" : "Doctor"}
          </button>
          <PrimaryStatus feedback={feedback} compact={Boolean(loadingPresentation)} />
          {transientNotice ? (
            <span className="transient-notice" data-testid="transient-notice">
              {transientNotice}
            </span>
          ) : null}
        </div>
      </WorkflowHeader>

      <WorkspaceContainer className={shellClassName}>
        <CadToolRail
          workspace={workspace}
          railMode={toolRailMode}
          onToggleRail={toggleToolRail}
          onOpenSettings={() => setSettingsOpen(true)}
          onSelectWorkspace={(id) => openWorkflowStep(id)}
          hideWorkflowIcons={experienceMode === "doctor"}
          navigationAllowed={(id) =>
            workflowSteps.find((step) => step.id === id)?.navigationAllowed ?? false
          }
          stepReason={(id) => workflowSteps.find((step) => step.id === id)?.reason ?? null}
        >
          <div className="cad-panel-heading">
            <div>
              {isScanWorkspace(workspace) ? (
                <span
                  className="eyebrow scan-workflow-status"
                  data-testid="scan-workflow-state"
                  data-scan-phase={scanPhase.phase}
                >
                  {scanPhase.step}
                </span>
              ) : (
                <span className="eyebrow">Tools</span>
              )}
              <h2>{workspaceLabel}</h2>
            </div>
            <span className="panel-index">{String(workflowStepIndex(workspace) + 1).padStart(2, "0")}</span>
          </div>
          {!(isScanWorkspace(workspace) && activeCase) && toolRailMode === "expanded" ? (
          <details
            className="workflow-step-brief"
            data-testid="workflow-step-brief"
            data-workflow-state={activeWorkflowStep?.state ?? "not_started"}
            data-canonical-next-action={nextAction?.id ?? "none"}
          >
            <summary className="eyebrow">Orientation</summary>
            <WorkflowOrientation where={orientation.where} now={orientation.now} next={orientation.next} />
          </details>
          ) : null}
          {workspace !== "case-intake" && activeCase && toolRailMode === "expanded" ? (
            <div className="cad-quick-actions" data-testid="scan-recovery-actions">
              <button
                className="text-button"
                onClick={() => setWorkspace("case-intake")}
                data-testid="goto-case-intake"
              >
                Case
              </button>
              {!canShowScene && isScanWorkspace(workspace) ? (
                <button
                  className="text-button"
                  onClick={() => focusScanInput("upper")}
                  data-testid="reimport-scans"
                >
                  Re-upload scans
                </button>
              ) : null}
              <button
                className="text-button"
                onClick={requestNewCase}
                disabled={isBusy}
                data-testid="secondary-new-case"
              >
                Start another case…
              </button>
            </div>
          ) : null}

          {workspace === "case-intake" && (
            <CaseIntakePanel
              patientReference={
                activeCase ? caseDisplayName(activeCase, patientReference) : patientReference
              }
              onPatientReferenceChange={setPatientReference}
              caseId={activeCase?.id ?? null}
              caseStatus={activeCase?.status ?? null}
              archUploads={archUploads}
              fileInputKeys={fileInputKeys}
              scanImportDisabled={!activeCase || backendTreatment || isBusy}
              isBusy={isBusy}
              bothArchesValid={bothArchesValid}
              backendTreatment={backendTreatment}
              processingStatus={processingStatus}
              segmentationReviewed={
                pipelineReviewStage !== null ||
                backendTreatment ||
                segmentationPresentation.hasCandidate
              }
              onCreateCase={() => beginCreateCaseSurface()}
              onRequestNewCase={requestNewCase}
              onOpenV1xDoctorDemo={() => void handleOpenV1xDoctorDemo()}
              onUpload={(arch, file) => void handleUploadAndValidate(arch, file)}
              onRemoveMesh={(arch) => void handleRemoveMesh(arch)}
              onAnalyzeCase={() => void handleReviewSegmentation()}
              onReviewTreatmentProposal={() => void handleGeneratePlan()}
              onOpenTreatmentPlan={() => {
                setDependencyNotice(null);
                setWorkspace("treatment-setup");
              }}
              primaryActionId={nextAction?.id ?? null}
              workflowLabel={scanPhase.actionLabel ?? scanPhase.step}
              workflowEnabled={scanPhase.actionLabel != null}
              treatmentSetupAllowed={
                backendTreatment || treatmentSetupAllowed(segmentationReview.kind)
              }
              scanBytesAvailable={{
                upper: Boolean(originalScanBuffers.upper),
                lower: Boolean(originalScanBuffers.lower),
              }}
              preparationPreview={preparationPreview}
              preparationJob={preparationJob}
              onPrepare={(arch, request) => void handlePrepare(arch, request)}
              onDismissPreview={() => setPreparationPreview(null)}
              onCancelPreparationJob={() => void handleCancelPreparationJob()}
              segmentationJob={segmentationJob}
              onStartSegmentation={(arch) => void handleStartSegmentation(arch)}
              onReviewSegmentation={(arch, request) => void handleSegmentationReview(arch, request)}
              doctorInputs={
                activeCase?.foundation ? (
                  <FoundationPanel
                    foundation={activeCase.foundation}
                    busy={isBusy}
                    onTransition={(to) =>
                      void refreshFoundation(() =>
                        api.transitionDoctorLifecycle(activeCase.id, to),
                      )
                    }
                    onSavePrescription={(prescription: DoctorPrescription) =>
                      void refreshFoundation(() =>
                        api.updateDoctorPrescription(activeCase.id, prescription),
                      )
                    }
                    onReview={(comment) =>
                      void refreshFoundation(() =>
                        api.recordDoctorReview(activeCase.id, {
                          action: "comment",
                          comment,
                          target: "case",
                        }),
                      )
                    }
                    onViewMode={(mode) =>
                      void refreshFoundation(() => api.setDoctorViewMode(activeCase.id, mode))
                    }
                  />
                ) : null
              }
            />
          )}
          {workspace === "analysis" && segmentationPresentation.hasCandidate ? (
            <SegmentationReviewNav {...segmentationReviewControls} />
          ) : null}
          {workspace === "analysis" && activeCase && !segmentationPresentation.hasCandidate ? (
            <AnalysisPanel
              bothArchesValid={bothArchesValid}
              diagnostic={pipelineDiagnostic}
              dentalIntelligence={dentalIntelligence}
              teeth={pipelineReviewStage?.teeth ?? []}
              validation={validation}
              hiddenToothIds={hiddenToothIds}
              onAnalyzeCase={() => void handleReviewSegmentation()}
              runBlocked={segmentationPresentation.state === "ENVIRONMENT_BLOCKED"}
              scanFirst
              scanBytesAvailable={Boolean(originalScanBuffers.upper || originalScanBuffers.lower)}
              onReimportScans={() => focusScanInput("upper")}
              onRequestNewCase={requestNewCase}
              workflowLabel={scanPhase.actionLabel ?? scanPhase.step}
              workflowEnabled={scanPhase.actionLabel != null}
              fixtureOnly={segmentationReview.kind === "fixture_test_only"}
              emphasizeRun={
                nextAction?.id === "review-segmentation" || nextAction?.id === "retry-segmentation"
              }
              onToggleToothVisibility={(instanceId) =>
                setHiddenToothIds((current) => {
                  const next = new Set(current);
                  if (next.has(instanceId)) next.delete(instanceId);
                  else next.add(instanceId);
                  return next;
                })
              }
            />
          ) : null}

          {workspace === "treatment-setup" && treatmentSetupLocked ? (
            <WorkflowPrerequisitePanel
              title="Treatment Setup unavailable"
              body="Review a valid segmentation before starting treatment setup."
              actionLabel="Go to Analysis"
              onAction={() => {
                setDependencyNotice(null);
                setWorkspace("analysis");
              }}
            />
          ) : null}

          {laterStageLocked ? (
            <WorkflowPrerequisitePanel
              title={`${workspaceLabel} unavailable`}
              body={
                activeWorkflowStep?.emptyState.why ??
                "Complete Treatment Setup before opening this stage."
              }
              actionLabel={treatmentUnlocked ? "Go to Treatment Setup" : "Go to Analysis"}
              onAction={() => {
                setDependencyNotice(null);
                setWorkspace(treatmentUnlocked ? "treatment-setup" : "analysis");
              }}
            />
          ) : null}

          {workspace === "treatment-setup" &&
          experienceMode === "technical" &&
          !treatmentSetupLocked &&
          !laterStageLocked ? (
            <OcclusionPanel
              document={activeCase?.occlusion_document ?? null}
              onAction={(request) => {
                void handleOcclusion(request);
              }}
            />
          ) : null}

          {workspace === "treatment-setup" && treatmentUnlocked ? (
            <SetupToolPalette
              activeTool={setupActiveTool}
              onSelectTool={setSetupActiveTool}
              coordinateFrame={setupCoordinateFrame}
              crownAxisAvailable={crownAxisAvailable}
              onCoordinateFrame={setSetupCoordinateFrame}
              showTargetGhost={showTargetGhost}
              onToggleTargetGhost={() => setShowTargetGhost((value) => !value)}
              showGeometricContact={showGeometricContact}
              onToggleGeometricContact={() => setShowGeometricContact(!showGeometricContact)}
              canUndo={undoStack.length > 0}
              canRedo={redoStack.length > 0}
              onUndo={() => void handleUndo()}
              onRedo={() => void handleRedo()}
              setupVersionLabel={setupVersionLabel}
              stagingRelationshipNote={stagingRelationshipNote}
            />
          ) : null}

          {(workspace === "treatment-setup" ||
            workspace === "staging" ||
            workspace === "refinement") &&
          treatmentAvailable ? (
            <ApplianceToolRail mode={applianceMode} onModeChange={setApplianceMode} />
          ) : null}

          {workspace === "treatment-setup" && treatmentUnlocked && experienceMode === "technical" ? (
            <TreatmentSetupFoundation
              document={activeCase?.treatment_setups?.[reviewArch] ?? null}
              prescription={activeCase?.foundation?.prescription ?? null}
              sessionSetupPresent={treatmentAvailable}
              onAction={(request) => {
                void handleTreatmentSetup(request);
              }}
            />
          ) : null}

          {workspace === "treatment-setup" && treatmentUnlocked ? (
            experienceMode === "technical" ? (
              <TreatmentSetupPanel
                bundle={reviewBundle}
                bothArchesValid={bothArchesValid}
                backendTreatment={backendTreatment}
                showOriginal={showOriginal}
                showTargetGhost={showTargetGhost}
                originalOpacity={originalOpacity}
                treatmentAvailable={treatmentAvailable}
                versionCompare={versionCompare}
                onGeneratePlan={() => void handleGeneratePlan()}
                emphasizeCreate={nextAction?.id === "create-treatment-plan"}
                onToggleInitialPosition={setShowOriginal}
                onToggleTargetPosition={setShowTargetGhost}
                onOriginalOpacityChange={setOriginalOpacity}
                onSelectAlternative={(alternativeId) =>
                  void handleSelectSetupAlternative(alternativeId)
                }
                onSaveVersion={(description) => void handleSaveSetupVersion(description)}
                onRestoreVersion={(versionId) => void handleRestoreSetupVersion(versionId)}
                onCompareVersions={(left, right) => void handleCompareSetupVersions(left, right)}
              />
            ) : (
              <details className="setup-doctor-versions" data-testid="setup-doctor-versions">
                <summary>Versions & readiness</summary>
                <TreatmentSetupPanel
                  bundle={reviewBundle}
                  bothArchesValid={bothArchesValid}
                  backendTreatment={backendTreatment}
                  showOriginal={showOriginal}
                  showTargetGhost={showTargetGhost}
                  originalOpacity={originalOpacity}
                  treatmentAvailable={treatmentAvailable}
                  versionCompare={versionCompare}
                  onGeneratePlan={() => void handleGeneratePlan()}
                  emphasizeCreate={nextAction?.id === "create-treatment-plan"}
                  onToggleInitialPosition={setShowOriginal}
                  onToggleTargetPosition={setShowTargetGhost}
                  onOriginalOpacityChange={setOriginalOpacity}
                  onSelectAlternative={(alternativeId) =>
                    void handleSelectSetupAlternative(alternativeId)
                  }
                  onSaveVersion={(description) => void handleSaveSetupVersion(description)}
                  onRestoreVersion={(versionId) => void handleRestoreSetupVersion(versionId)}
                  onCompareVersions={(left, right) => void handleCompareSetupVersions(left, right)}
                />
              </details>
            )
          ) : null}

          {workspace === "staging" && treatmentAvailable ? (
            <StagingFoundation
              document={activeCase?.staging_documents?.[reviewArch] ?? null}
              onAction={(request) => {
                void handleStaging(request);
              }}
            />
          ) : null}

          {workspace === "staging" && treatmentAvailable ? (
            <AppliancesPanel
              document={activeCase?.staging_documents?.[reviewArch] ?? null}
              onAction={(request) => {
                void handleStaging(request);
              }}
            />
          ) : null}

          {workspace === "staging" && treatmentAvailable ? (
            <StagingPanel
              stages={reviewBundle.stages}
              selectedIndex={stageIndex}
              isPlaying={isPlaying}
              showUpper={showUpper}
              showLower={showLower}
              showMovementVectors={showMovementVectors}
              treatmentAvailable={treatmentAvailable}
              recalculationState={recalculationState}
              smartStaging={reviewBundle.smartStaging}
              onSelectStage={(index) => {
                setStageIndex(index);
                setIsPlaying(false);
              }}
              onTogglePlay={() => setIsPlaying((playing) => !playing)}
              onShowUpper={setShowUpper}
              onShowLower={setShowLower}
              onShowMovementVectors={setShowMovementVectors}
              onRecalculate={() => void handleRecalculate()}
              onRegenerateStaging={() => void handleRegenerateStaging()}
              onSaveStagingVersion={() => void handleSaveStagingVersion()}
            />
          ) : null}

          {workspace === "refinement" && treatmentAvailable ? (
            <RefinementPanel bundle={reviewBundle} treatmentAvailable={treatmentAvailable} />
          ) : null}
          {workspace === "refinement" && treatmentAvailable ? (
            <DoctorRefinementPanel
              document={activeCase?.refinement_document ?? null}
              validation={activeCase?.validation_document ?? null}
              stagingFreshness={stagingFreshness}
              onRegenerateStaging={() => void handleRegenerateStaging()}
              onAction={(request) => {
                void handleRefinement(request);
              }}
            />
          ) : null}
          {workspace === "validation" && treatmentAvailable && experienceMode === "technical" ? (
            <ValidationReportPanel
              document={activeCase?.validation_document ?? null}
              onAction={(request) => {
                void handleValidation(request);
              }}
            />
          ) : null}

          {workspace === "validation" && treatmentAvailable && experienceMode === "technical" ? (
            <ValidationWorkflowPanel bundle={reviewBundle} stage={activeReviewStage} />
          ) : null}

          {workspace === "production" && treatmentAvailable && experienceMode === "technical" ? (
            <FinalReviewPanel
              document={activeCase?.final_review_document ?? null}
              onAction={(request) => {
                void handleFinalReview(request);
              }}
            />
          ) : null}

          {workspace === "production" && treatmentAvailable && experienceMode === "technical" ? (
            <ManufacturingPrepPanel
              document={activeCase?.manufacturing_document ?? null}
              onAction={(request) => {
                void handleManufacturing(request);
              }}
            />
          ) : null}

          {workspace === "production" && treatmentAvailable && experienceMode === "technical" ? (
            <ProductionPanel
              bundle={reviewBundle}
              treatmentAvailable={treatmentAvailable}
              onExport={() => void handleExportRequest()}
              onSelectProductionSource={(stageIndex, sourceKind) => {
                if (!activeCase?.id) return;
                void api
                  .selectProductionSource(activeCase.id, {
                    stage_index: stageIndex,
                    source_kind: sourceKind,
                  })
                  .then((bundle) => setReviewBundle(bundle))
                  .catch(() => undefined);
              }}
            />
          ) : null}

          {import.meta.env.MODE === "test" && (
            <button
              className="production-test-hook"
              aria-label="Load engineering demo"
              onClick={() => void handleLoadEngineeringDemo()}
            />
          )}

          {inlineError && (
            <div className="error-message" data-testid="inline-error">
              {inlineError}
            </div>
          )}
        </CadToolRail>

        <section
          className={`cad-viewport-column${isScanWorkspace(workspace) ? " is-scan-viewport" : ""}`}
          data-testid="layout-viewport"
        >
          {experienceMode === "technical" ||
          (presentationLabels.length === 0 &&
            (widgets.length > 0 ||
              (workspace === "analysis" && segmentationPresentation.hasCandidate))) ? (
          <div className="cad-viewport-header">
            <div>
              {experienceMode === "doctor" ? null : (
                <>
                  <span className="eyebrow">{workspaceLabel}</span>
                  <h1>{workspaceLabel}</h1>
                </>
              )}
              {workspace === "analysis" &&
              segmentationPresentation.hasCandidate &&
              (experienceMode === "technical" || presentationLabels.length === 0) ? (
                <SegmentationReviewSummary presentation={segmentationPresentation} />
              ) : null}
            </div>
            {experienceMode === "technical" ? <SmartWidgets models={widgets} /> : null}
          </div>
          ) : null}
          {workspace === "treatment-setup" && experienceMode === "technical" ? (
            <AttachmentEditor
              state={attachmentEditor}
              onArm={(armed) => {
                attachmentPasteRef.current = false;
                setAttachmentEditor((current) => armAttachmentPlacement(current, armed));
              }}
              onSelect={(lineageId) =>
                setAttachmentEditor((current) => selectAttachment(current, lineageId))
              }
              onType={(attachmentType: AttachmentType) =>
                setAttachmentEditor((current) =>
                  current.selectedLineageId
                    ? setAttachmentType(current, current.selectedLineageId, attachmentType)
                    : setAttachmentDraft(current, { attachmentType }),
                )
              }
              onDraft={(shape) =>
                setAttachmentEditor((current) => setAttachmentDraft(current, shape))
              }
              onApply={(shape) =>
                setAttachmentEditor((current) => {
                  if (!current.selectedLineageId) return current;
                  const rotated = rotateAttachment(
                    current,
                    current.selectedLineageId,
                    shape.yawRadians,
                    shape.tiltRadians,
                  );
                  if (rotated.lastRefusal) return rotated;
                  const resized = resizeAttachment(rotated, current.selectedLineageId, [
                    shape.width,
                    shape.height,
                    shape.depth,
                  ]);
                  const record = resized.records.find((item) => item.lineageId === current.selectedLineageId);
                  if (record && activeCase) {
                    const plan = activeStagingPlan(activeCase.staging_documents?.[reviewArch] ?? null);
                    if (plan?.staging_id) {
                      void handleStaging({
                        action: "edit_attachment",
                        staging_id: plan.staging_id,
                        attachment_reference: record.lineageId,
                        instance_id: record.toothInstanceId,
                        definition_id: record.attachmentType,
                        translation: [...record.position],
                        rotation: [...record.orientation],
                        width: shape.width,
                        height: shape.height,
                        depth: shape.depth,
                        actor_role: "doctor",
                      });
                    }
                  }
                  return resized;
                })
              }
              onRemove={() =>
                setAttachmentEditor((current) => {
                  const lineageId = current.selectedLineageId;
                  if (!lineageId) return current;
                  if (activeCase) {
                    const plan = activeStagingPlan(activeCase.staging_documents?.[reviewArch] ?? null);
                    if (plan?.staging_id) {
                      void handleStaging({
                        action: "remove_attachment",
                        staging_id: plan.staging_id,
                        attachment_reference: lineageId,
                        actor_role: "doctor",
                      });
                    }
                  }
                  return removeAttachment(current, lineageId);
                })
              }
              onUndo={() => setAttachmentEditor((current) => undoAttachment(current))}
              onRedo={() => setAttachmentEditor((current) => redoAttachment(current))}
              onCopy={() =>
                setAttachmentEditor((current) =>
                  current.selectedLineageId
                    ? copyAttachment(current, current.selectedLineageId)
                    : current,
                )
              }
              onPaste={() => {
                attachmentPasteRef.current = true;
                setAttachmentEditor((current) => armAttachmentPlacement(current, true));
              }}
            />
          ) : null}
          {workspace === "treatment-setup" && treatmentAvailable && experienceMode === "technical" ? (
            <VirtualSetupBar
              movedCount={reviewBundle.treatmentSetup?.moved_tooth_count ?? reviewBundle.editHistory.length}
              showSource={showOriginal}
              showTarget={showTargetGhost}
              canRevert={reviewBundle.editHistory.length > 0}
              selectedLabel={selectedDoctorLabel}
              onShowSource={setShowOriginal}
              onShowTarget={setShowTargetGhost}
              onRevert={() => void handleResetAll()}
            />
          ) : null}
          {workspace !== "analysis" && pipelineDiagnostic && experienceMode === "technical" ? (
            <SegmentationReviewStrip
              model={segmentationReview}
              patientReference={activeCase?.patient_reference ?? patientReference}
              compact
            />
          ) : null}
          <div className="cad-viewport-frame">
            {showImportedScan ? (
              <ScanViewportBar
                archMode={archMode}
                onArchMode={setArchMode}
                scanPrimary={scanPrimary}
                localCache={localScanCache.upper || localScanCache.lower}
                onFitAll={() => issueCamera(fitAllCommand())}
                onFitArch={() =>
                  issueCamera({
                    type: "fit-arch",
                    arch: archMode === "lower" ? "lower" : "upper",
                  })
                }
                onStandardView={(preset) => issueCamera({ type: "preset", preset })}
              />
            ) : null}
            {workspace === "analysis" &&
            !segmentationPresentation.hasCandidate &&
            canShowScene &&
            (segmentationReview.kind === "blocked_by_environment" ||
              segmentationReview.kind === "failed" ||
              segmentationReview.kind === "not_available") ? (
              <div className="scan-status-dock">
                <SegmentationUnavailableState {...segmentationReviewControls} layout="banner" />
              </div>
            ) : null}
            {workspace === "analysis" && !canShowScene ? (
              <div className="scan-session-unavailable" data-testid="scan-session-unavailable">
                <h2>Scan unavailable in this browser session</h2>
                <p>
                  The case record is loaded, but scan bytes are not available here. Import the scans
                  again to view them. Segmentation status is unchanged.
                </p>
                <div className="scan-session-actions">
                  <button
                    type="button"
                    className="primary-button"
                    data-testid="scan-unavailable-reimport"
                    onClick={() => focusScanInput("upper")}
                  >
                    Re-import scans
                  </button>
                  <button
                    type="button"
                    className="secondary-button"
                    data-testid="scan-unavailable-new-case"
                    onClick={requestNewCase}
                    disabled={isBusy}
                  >
                    Start another case…
                  </button>
                </div>
                {experienceMode === "technical" ? (
                  <details className="segmentation-technical-details">
                    <summary>Technical details</summary>
                    <p data-testid="segmentation-primary-explanation">
                      {segmentationReview.whatHappened}
                    </p>
                  </details>
                ) : null}
              </div>
            ) : null}
            {workspace === "analysis" ? (
              <details className="scan-input-note">
                <summary>Scan input</summary>
                <p data-testid="analysis-segmentation-input">
                  {segmentationInputNote(archUploads[reviewArch].intake)}
                </p>
              </details>
            ) : null}
            {presentationLabels.length > 0 ? (
              <SegmentationReviewDesk
                model={segmentationReview}
                upperCount={upperPresentationCount}
                lowerCount={lowerPresentationCount}
                selectedLabel={selectedDoctorLabel}
                isolateActive={isolateSelectedTooth}
                onIsolateToggle={() => setIsolateSelectedTooth((value) => !value)}
                experienceMode={experienceMode}
                reconstructionPhase={reconstructionPhase}
                reconstructionMessage={reconstructionMessage}
                reconstructionBusy={reconstructionBusy}
                reconstructionAvailable={Boolean(activeCase && treatmentAvailable)}
                onRebuild={() => void handleReconstructionRebuild()}
                onEnterVerify={handleEnterReconstructionVerify}
                presentationBaseAvailable={reconstructionBases.length > 0}
                showPresentationBase={showPresentationBase}
                onTogglePresentationBase={() => setShowPresentationBase((value) => !value)}
                presentationBaseTechnicalNote={presentationBaseTechnicalNote}
                showCervicalBoundaries={showCervicalBoundaries}
                onToggleCervicalBoundaries={() => setShowCervicalBoundaries((value) => !value)}
                segmentationLabelView={segmentationLabelView}
                onSegmentationLabelView={setSegmentationLabelView}
                refinementTechnicalNote={
                  reconstructionPresentation?.patient_gingiva_note
                    ? reconstructionPresentation.patient_gingiva_note
                    : reconstructionPresentation?.truth_state === "OBSERVED_SEGMENTED"
                    ? `Derived refinement · ${reconstructionPresentation.algorithm ?? "segmentation_surface"} · ${
                        reconstructionPresentation.algorithm_version ?? ""
                      } · ${(reconstructionPresentation.artifact_sha256 ?? "").slice(0, 12)} · not AI prediction`
                    : null
                }
                gingivaSurfaceAvailable={Boolean(gingivaDesignSummary)}
                gingivaSurfaceMode={gingivaSurfaceMode}
                onGingivaSurfaceMode={(mode) => void changeGingivaSurfaceMode(mode)}
                gingivaSurfaceSummary={gingivaDesignSummary}
                boundaryEditingState="NOT_AVAILABLE"
                boundaryEditingReason="Face-level edit map not yet safe for freeform clinical editing."
                onFitSelected={() => {
                  if (!selectedTooth) return;
                  issueCamera({ type: "fit-selection", keys: [selectedTooth] });
                }}
                onHideSelected={() => {
                  if (!selectedTooth) return;
                  const tooth = reviewTeeth.find((item) => item.toothRef === selectedTooth);
                  if (!tooth || typeof tooth.instanceId !== "number") return;
                  setHiddenToothIds((current) => {
                    const next = new Set(current);
                    if (next.has(tooth.instanceId)) next.delete(tooth.instanceId);
                    else next.add(tooth.instanceId);
                    return next;
                  });
                }}
                selectedHidden={Boolean(
                  selectedTooth &&
                    reviewTeeth.some(
                      (tooth) =>
                        tooth.toothRef === selectedTooth &&
                        typeof tooth.instanceId === "number" &&
                        hiddenToothIds.has(tooth.instanceId),
                    ),
                )}
              />
            ) : null}
            {canShowScene && sceneGraph ? (
              <StageViewer
                stage={activeReviewStage}
                sceneGraph={sceneGraph}
                targetStage={targetStage}
                selectedTooth={selectedTooth}
                multiSelectedTeeth={multiSelectedKeys}
                showUpper={showUpper}
                showLower={showLower}
                isolatedArch={isolatedArch}
                isolatedToothKey={isolatedToothKey}
                showOriginal={showOriginal || showImportedScan}
                scanPrimary={scanPrimary}
                originalOpacity={originalOpacity}
                wireframe={professionalSettings.wireframe || wireframe}
                selectionHighlight={professionalSettings.selectionOutline}
                showViewCube={professionalSettings.showViewCube}
                showGrid={professionalSettings.showGrid}
                showAxes={professionalSettings.showAxes}
                orbitSensitivity={professionalSettings.orbitSensitivity}
                renderQuality={professionalSettings.renderQuality}
                viewerBackground={professionalSettings.background}
                labeledSourceArches={correctedLabeledSource}
                gingivaSurfaceMode={
                  segmentationSubstep === "edit-scans" ? "existing" : gingivaSurfaceMode
                }
                gingivaDesignProposals={viewerGingivaDesignProposals}
                scanBaseDesignProposals={viewerScanBaseDesignProposals}
                experienceMode={experienceMode}
                hiddenToothIds={hiddenToothIds}
                gizmoMode={gizmoMode}
                onGizmoMovement={handleGizmoMovement}
                transformEnabled={
                  treatmentAvailable &&
                  reconstructionPhase !== "REBUILDING" &&
                  reconstructionPhase !== "BASE_BUILDING" &&
                  !reconstructionBusy &&
                  canTransformTooth(draftMovement) &&
                  !prescriptionLocked &&
                  (workspace !== "treatment-setup" ||
                    setupActiveTool === "move" ||
                    setupActiveTool === "rotate")
                }
                showTechnicalOverlays={
                  showGeometricContact &&
                  (workspace === "treatment-setup" ||
                    workspace === "staging" ||
                    workspace === "refinement" ||
                    experienceMode === "technical")
                }
                onSelectTooth={handleSelectTooth}
                onRegionSelect={handleRegionSelect}
                onClearSelection={handleClearSelection}
                onHoverTooth={setHoveredToothKey}
                hoveredToothKey={hoveredToothKey}
                cameraCommand={cameraCommand}
                labelMode={resolveViewerLabelMode(
                  professionalSettings.labels,
                  segmentationSubstep === "verify",
                )}
                surfaceLabels={
                  resolveViewerLabelMode(
                    professionalSettings.labels,
                    segmentationSubstep === "verify",
                  ) !== "off"
                }
                showBuiltinCameraTools={false}
                presentationLabelsByKey={
                  new Map(
                    presentationLabels.map((label) => [
                      label.toothRef,
                      experienceMode === "technical"
                        ? label.technicalLabel
                        : doctorModeToothLabel(label),
                    ]),
                  )
                }
                onFit={() => undefined}
                onReset={() => undefined}
                fv04Instances={fv04Instances}
                onFv04Pick={setFv04SelectedInstanceId}
                iprSites={reviewBundle.iprSites}
                iprFreshness={reviewBundle.clinicalTools?.freshness ?? null}
                attachmentEditor={
                  workspace === "treatment-setup" ||
                  ((workspace === "staging" || workspace === "refinement") &&
                    applianceMode === "attachment")
                    ? attachmentEditor
                    : null
                }
                onAttachmentPlace={handleAttachmentPlace}
                onAttachmentSelect={(lineageId) =>
                  setAttachmentEditor((current) => selectAttachment(current, lineageId))
                }
                onAttachmentReposition={handleAttachmentReposition}
                onAttachmentRotate={handleAttachmentRotate}
                contextualToolbar={
                  <ContextualWorkspaceToolbar
                    context={toolbar.context}
                    tools={toolbarTools}
                    advanced={toolbarMore}
                    unavailable={toolbarWithheld}
                    onTool={handleTool}
                    extra={
                      selectedTooth && (workspace === "treatment-setup" || workspace === "refinement") ? (
                        <ContextualToothToolbar
                          embedded
                          label={selectedDoctorLabel ?? selectedTooth}
                          arch={selection.arch}
                          gizmoMode={gizmoMode}
                          onGizmoMode={setGizmoMode}
                          canEdit={treatmentAvailable && draftMovement !== null}
                          canTransform={canTransformTooth(draftMovement)}
                          isDirty={
                            draftMovement !== null &&
                            currentProposalTooth !== null &&
                            hasMovementChanges(draftMovement, currentProposalTooth.movement)
                          }
                          locked={Boolean(draftMovement?.locked)}
                          excluded={Boolean(draftMovement?.excluded)}
                          showTargetGhost={showTargetGhost}
                          targetGhostAvailable={treatmentAvailable}
                          showMovementVectors={showMovementVectors}
                          onToggleTargetGhost={() => setShowTargetGhost((value) => !value)}
                          onToggleMovementVectors={() => setShowMovementVectors((value) => !value)}
                          onToggleLocked={() =>
                            setDraftMovement((current) =>
                              current ? { ...current, locked: !current.locked } : current,
                            )
                          }
                          onToggleExcluded={() =>
                            setDraftMovement((current) =>
                              current ? { ...current, excluded: !current.excluded } : current,
                            )
                          }
                          onApply={() => void handleApplyEdit()}
                          onCancel={handleCancelEdit}
                          onClearSelection={handleClearSelection}
                          commitOwnedByInspector
                        />
                      ) : null
                    }
                  />
                }
              />
            ) : (
              <>
              {isScanWorkspace(workspace) ? null : (
              <ContextualWorkspaceToolbar
                context={toolbar.context}
                tools={toolbarTools}
                advanced={toolbarMore}
                unavailable={toolbarWithheld}
                onTool={handleTool}
              />
              )}
              {workspace === "analysis" || treatmentSetupLocked || laterStageLocked ? null : (
              <ProductionEmptyState
                title={
                  segmentationReview.kind === "blocked_by_environment"
                    ? "Segmentation blocked"
                    : segmentationReview.kind === "failed"
                      ? "Segmentation failed"
                      : segmentationReview.kind === "not_available"
                        ? "Segmentation not available"
                        : segmentationReview.kind === "fixture_test_only"
                          ? "Fixture geometry only"
                          : activeCase
                            ? "No tooth surfaces yet"
                            : "Prepare a case to begin"
                }
                detail={
                  segmentationReview.kind === "not_run"
                    ? (reviewBundle.unavailableReason ??
                      "Import upper and lower scans to establish the dental workspace.")
                    : segmentationReview.whatHappened
                }
                action={
                  workspace !== "case-intake" && segmentationReview.kind === "not_run" ? (
                    <button
                      className="secondary-button"
                      onClick={() => setWorkspace("case-intake")}
                    >
                      Go to Case
                    </button>
                  ) : undefined
                }
              />
              )}
              </>
            )}
            {presentationLabels.length > 0 ? (
              <DentalMapSurface>
                <DentalMap
                  labels={presentationLabels}
                  kind={segmentationReview.kind}
                  selectedKeys={selectedMapKeys}
                  hoveredKey={hoveredToothKey}
                  experienceMode={experienceMode}
                  surfaceMode={
                    workspace === "treatment-setup" || workspace === "staging"
                      ? dentalSurfaceMode
                      : "map"
                  }
                  onSurfaceModeChange={
                    workspace === "treatment-setup" || workspace === "staging"
                      ? setDentalSurfaceMode
                      : undefined
                  }
                  teeth={reviewTeeth}
                  stagingMetrics={workspace === "staging" || workspace === "refinement"}
                  stageIndex={stageIndex}
                  applianceIndicators={
                    workspace === "treatment-setup" ||
                    workspace === "staging" ||
                    workspace === "refinement"
                      ? applianceIndicators
                      : []
                  }
                  onApplianceIndicator={(toothRef, kind) => {
                    handleSelectTooth(toothRef);
                    setApplianceMode(kind);
                    issueCamera({ type: "fit-selection", keys: [toothRef] });
                    if (kind === "ipr") {
                      const site = reviewBundle.iprSites.find(
                        (item) =>
                          item.toothRefA === toothRef ||
                          item.toothRefB === toothRef ||
                          String(item.toothA) === toothRef ||
                          String(item.toothB) === toothRef,
                      );
                      if (site) setSelectedIprSiteId(site.siteId);
                      setShowGeometricContact(true);
                    }
                  }}
                  hiddenToothRefs={
                    hiddenToothIds.size
                      ? new Set(
                          reviewTeeth
                            .filter((tooth) => hiddenToothIds.has(tooth.instanceId))
                            .map((tooth) => toothReviewLabel(tooth).toothRef),
                        )
                      : undefined
                  }
                  onSelect={(toothRef, additive) => {
                    handleSelectTooth(toothRef, { additive });
                    issueCamera({ type: "fit-selection", keys: [toothRef] });
                  }}
                  onHover={setHoveredToothKey}
                />
              </DentalMapSurface>
            ) : null}
            {pipelineDiagnostic?.experimental && workspace !== "analysis" && (
              <ViewerOverlay>
                <span className="cad-provenance-badge">Analysis source under review</span>
              </ViewerOverlay>
            )}
          </div>
          {workspace === "analysis" ? (
            <SegmentationReviewActions {...segmentationReviewControls} />
          ) : null}
          {showStageTimeline && (
            <BottomTimeline>
              <StageTimeline
                stages={reviewBundle.stages}
                selectedIndex={stageIndex}
                isPlaying={isPlaying}
                onSelect={(index) => {
                  setStageIndex(index);
                  setIsPlaying(false);
                }}
                onPrevious={() => setStageIndex((index) => Math.max(0, index - 1))}
                onNext={() =>
                  setStageIndex((index) => Math.min(reviewBundle.stages.length - 1, index + 1))
                }
                onTogglePlay={() => setIsPlaying((playing) => !playing)}
                markers={{
                  iprStages: new Set(
                    reviewBundle.iprSites
                      .map((site) => site.stage)
                      .filter((stage): stage is number => stage != null),
                  ),
                  attachmentStages: new Set(
                    reviewBundle.attachmentSites
                      .map((site) => site.stage)
                      .filter((stage): stage is number => stage != null),
                  ),
                }}
                relationshipNote={stagingRelationshipNote}
                smartStaging={reviewBundle.smartStaging}
                iprSites={reviewBundle.iprSites}
                onRegenerate={() => void handleRegenerateStaging()}
                stagingMode={
                  workspace === "staging" || workspace === "refinement" ? stagingMode : "simple"
                }
                onStagingModeChange={
                  workspace === "staging" || workspace === "refinement"
                    ? setStagingMode
                    : undefined
                }
                historyVersions={
                  workspace === "staging" || workspace === "refinement"
                    ? stagingHistoryVersions
                    : []
                }
                onRestoreVersion={
                  workspace === "staging" || workspace === "refinement"
                    ? (id) => void handleRestoreStagingVersion(id)
                    : undefined
                }
                eventHandlers={{
                  onIprMarker: (index) => {
                    const site = reviewBundle.iprSites.find((item) => item.stage === index);
                    const key = site?.toothRefA ?? site?.toothRefB;
                    if (site) setSelectedIprSiteId(site.siteId);
                    if (key) {
                      handleSelectTooth(key);
                      issueCamera({ type: "fit-selection", keys: [key] });
                    }
                    setApplianceMode("ipr");
                    setShowGeometricContact(true);
                  },
                  onAttachmentMarker: (index) => {
                    const site = reviewBundle.attachmentSites.find((item) => item.stage === index);
                    const key = site?.toothRef;
                    if (key) {
                      handleSelectTooth(key);
                      issueCamera({ type: "fit-selection", keys: [key] });
                    }
                    setApplianceMode("attachment");
                  },
                  onContactMarker: () => {
                    setApplianceMode("ipr");
                    setShowGeometricContact(true);
                  },
                }}
              >
                {(workspace === "staging" || workspace === "refinement") &&
                showMovementLayer ? (
                  <StagingMovementLayer
                    stages={reviewBundle.stages}
                    stageIndex={stageIndex}
                    selectedToothKey={selectedTooth}
                    displayLabel={selectedDoctorLabel ?? "Tooth"}
                    metric={stagingMetric}
                    onMetricChange={setStagingMetric}
                    experienceMode={experienceMode}
                  />
                ) : null}
                {(workspace === "staging" || workspace === "refinement") &&
                showArchSummary ? (
                  <StagingArchSummary
                    stage={activeReviewStage}
                    labels={presentationLabels}
                    selectedKeys={selectedMapKeys}
                    experienceMode={experienceMode}
                    onSelectTooth={(toothRef) => {
                      handleSelectTooth(toothRef);
                      issueCamera({ type: "fit-selection", keys: [toothRef] });
                    }}
                  />
                ) : null}
                {(workspace === "staging" || workspace === "refinement") &&
                stagingMode === "advanced" ? (
                  <StagingCapabilityNotes />
                ) : null}
              </StageTimeline>
            </BottomTimeline>
          )}
        </section>

        <RightInspector>
          <button
            type="button"
            className="v11-inspector-toggle"
            data-testid="v11-inspector-toggle"
            aria-expanded={!inspectorIsMinimized}
            onClick={toggleInspector}
          >
            {inspectorIsMinimized ? "Inspector ›" : "‹ Inspector"}
          </button>
          <div className="v11-inspector-scroll">
          {workspace === "analysis" ? (
            segmentationPresentation.hasCandidate ? (
            <>
            {experienceMode === "technical" ? (
              <ToothAnatomySection
                hasReview={Boolean(segmentationReviewControls.segmentation?.review?.instances?.length)}
                anatomy={segmentationReviewControls.segmentation?.review?.anatomy ?? null}
                selectedInstanceId={fv04SelectedInstanceId}
                onAdjustAxis={(instanceId, direction, comment) => {
                  void handleSegmentationReview(reviewArch, {
                    action: "adjust_axis",
                    instance_id: instanceId,
                    direction,
                    comment,
                    actor_role: "doctor",
                  });
                }}
              />
            ) : null}
            {segmentationPresentation.selectedId ? (
              experienceMode === "technical" ? (
                <SegmentationInstanceInspector {...segmentationReviewControls} />
              ) : (
                <section className="adaptive-inspector" data-testid="adaptive-inspector">
                  <header>
                    <span className="eyebrow">Tooth</span>
                    <h2 data-testid="segmentation-inspector-selected">
                      {selectedDoctorLabel ?? "Selected tooth"}
                    </h2>
                  </header>
                  <p className="cad-review-note">Review the tooth in the viewport.</p>
                </section>
              )
            ) : (
              <section
                className="adaptive-inspector is-minimized"
                data-testid="adaptive-inspector"
                data-inspector-mode="collapsed"
              >
                <header>
                  <span className="eyebrow">Inspector</span>
                </header>
                <p data-testid="segmentation-inspector-idle">Select a tooth to continue.</p>
              </section>
            )}
            </>
            ) : (
              <div className="cad-inspector-section" data-testid="analysis-scan-inspector">
                <span className="eyebrow">Review</span>
                <h2>
                  {segmentationReview.kind === "blocked_by_environment"
                    ? "Blocked by environment"
                    : segmentationReview.kind === "failed"
                      ? "Review unavailable"
                      : "Segmentation unavailable"}
                </h2>
                <div className="cad-stat-row">
                  <span>Upper</span>
                  <strong>{formatIntakeUploadState(archUploads.upper.state)}</strong>
                </div>
                <div className="cad-stat-row">
                  <span>Lower</span>
                  <strong>{formatIntakeUploadState(archUploads.lower.state)}</strong>
                </div>
                <div className="cad-stat-row">
                  <span>Scan</span>
                  <strong>
                    {originalScanBuffers.upper || originalScanBuffers.lower
                      ? "Imported scan visible"
                      : "Unavailable for this session"}
                  </strong>
                </div>
                {experienceMode === "technical" ? (
                  <details className="segmentation-technical-details" data-testid="analysis-blocked-technical">
                    <summary>Technical details</summary>
                    <p data-testid="analysis-runtime-blocker">
                      {segmentationReview.runtimeBlocker ?? segmentationReview.whatHappened}
                    </p>
                  </details>
                ) : (
                  <p className="cad-review-note" data-testid="analysis-runtime-blocker">
                    {segmentationReview.kind === "blocked_by_environment"
                      ? "This workstation cannot run segmentation right now. Your case is unchanged."
                      : "Segmentation is unavailable for this case."}
                  </p>
                )}
              </div>
            )
          ) : workspace === "case-intake" ? (
            <CaseIntakeInspector
              caseId={activeCase?.id ?? null}
              patientReference={activeCase?.patient_reference ?? patientReference}
              caseStatus={activeCase?.status ?? null}
              archUploads={archUploads}
              processingStatus={processingStatus}
              scanBytesAvailable={{
                upper: Boolean(originalScanBuffers.upper),
                lower: Boolean(originalScanBuffers.lower),
              }}
            />
          ) : treatmentSetupLocked || laterStageLocked ? (
            <div className="cad-inspector-section" data-testid="workflow-prerequisite-inspector">
              <span className="eyebrow">Locked</span>
              <h2>{treatmentSetupLocked ? "Setup" : "Next step"}</h2>
              <p className="cad-review-note">
                {treatmentSetupLocked
                  ? "Review segmentation before opening Setup."
                  : "Create a treatment setup before opening this step."}
              </p>
            </div>
          ) : (
            <>
          {!(
            (workspace === "validation" || workspace === "production") &&
            experienceMode === "doctor"
          ) ? (
            <AdaptiveInspector
              model={inspectorModel}
              minimized={inspectorIsMinimized}
              onToggle={toggleInspector}
            />
          ) : null}
          {inspectorIsMinimized ? null : (
            <>
              {(workspace === "treatment-setup" ||
                workspace === "staging" ||
                workspace === "refinement") &&
              applianceMode ? (
                <ApplianceCadDesk
                  mode={applianceMode}
                  document={stagingDocForAppliances}
                  iprProps={{
                    sites: reviewBundle.iprSites,
                    selectedSiteId: selectedIprSiteId,
                    onSelectSite: (siteId) => {
                      setSelectedIprSiteId(siteId);
                      const site = reviewBundle.iprSites.find((item) => item.siteId === siteId);
                      const key = site?.toothRefA ?? site?.toothRefB;
                      if (key) {
                        handleSelectTooth(key);
                        issueCamera({ type: "fit-selection", keys: [key] });
                      }
                    },
                    onAmountChange: (siteId, amount) => void handleIPRAmount(siteId, amount),
                    onResetAmount: (siteId) => {
                      void handleIPRAmount(siteId, 0);
                    },
                    onAccept: (siteId) => void handleIPRStatus(siteId, "accepted"),
                    showAllIpr,
                    onToggleShowAll: setShowAllIpr,
                    onEditStagingIpr: (recordId, amount) => {
                      const plan = appliancePlan;
                      if (!plan?.staging_id) return;
                      void handleStaging({
                        action: "edit_ipr",
                        staging_id: plan.staging_id,
                        record_id: recordId,
                        amount,
                        actor_role: "doctor",
                      });
                    },
                    onCreateStagingIpr: (amount) => {
                      const plan = appliancePlan;
                      if (!plan?.staging_id || selectedMapKeys.length < 2) return;
                      void handleStaging({
                        action: "create_ipr",
                        staging_id: plan.staging_id,
                        stage_index: stageIndex,
                        affected_instances: selectedMapKeys.slice(0, 2),
                        amount,
                        actor_role: "doctor",
                      });
                    },
                    canCreateStagingIpr: Boolean(appliancePlan?.staging_id) && selectedMapKeys.length >= 2,
                    stageIndex,
                    experienceMode,
                    staleNote:
                      reviewBundle.clinicalTools?.freshness === "stale"
                        ? "clinical tools stale relative to setup/staging"
                        : null,
                  }}
                  attachmentProps={{
                    selectedDefinitionId: selectedAttachmentDefinitionId,
                    onSelectDefinition: (definitionId) => {
                      setSelectedAttachmentDefinitionId(definitionId);
                      setAttachmentEditor((current) =>
                        setAttachmentDraft(current, {
                          attachmentType: definitionId as AttachmentType,
                        }),
                      );
                    },
                    editor: attachmentEditor,
                    onArmPlace: () => {
                      attachmentPasteRef.current = false;
                      setAttachmentEditor((current) => armAttachmentPlacement(current, true));
                    },
                    onCommitStaging: () => void handleCommitAttachmentPlacement(),
                    canCommitStaging: Boolean(
                      appliancePlan?.staging_id &&
                        attachmentEditor.selectedLineageId &&
                        attachmentEditor.records.length > 0,
                    ),
                    placementUnavailableReason: !appliancePlan?.staging_id
                      ? "Attachment placement unavailable — generate staging first."
                      : !selectedTooth
                        ? "Attachment placement unavailable for this tooth — select a tooth with crown surface."
                        : null,
                    proposalSites: reviewBundle.attachmentSites,
                    experienceMode,
                    draftType: (selectedAttachmentDefinitionId ?? "rectangular") as AttachmentType,
                  }}
                  auxiliaryProps={{
                    selectedType: auxiliaryType,
                    onSelectType: setAuxiliaryType,
                    onCreate: () => {
                      const plan = appliancePlan;
                      if (!plan?.staging_id) return;
                      void handleStaging({
                        action: "create_auxiliary",
                        staging_id: plan.staging_id,
                        auxiliary_type: auxiliaryType,
                        placement_stage: stageIndex,
                        removal_stage: Math.min(
                          stageIndex + 1,
                          Math.max((plan.stage_count ?? reviewBundle.stages.length) - 1, stageIndex + 1),
                        ),
                        instance_id: selectedTooth ?? undefined,
                        actor_role: "doctor",
                      });
                    },
                    canCreate: Boolean(appliancePlan?.staging_id),
                    stageIndex,
                  }}
                />
              ) : null}
              {oneToothEditing && selectedFixtureTooth && !applianceMode ? (
                workspace === "treatment-setup" ? (
                  <ToothSetupInspector
                    tooth={selectedFixtureTooth}
                    displayLabel={selectedDoctorLabel ?? "Selected tooth"}
                    draftMovement={draftMovement}
                    originalMovement={currentProposalTooth?.movement ?? null}
                    isDirty={
                      draftMovement !== null &&
                      currentProposalTooth !== null &&
                      hasMovementChanges(draftMovement, currentProposalTooth.movement)
                    }
                    interactionState={toothInteractionState}
                    prescriptionLocked={prescriptionLocked}
                    prescriptionOverrideAvailable={Boolean(
                      activeCase?.treatment_setups?.[reviewArch],
                    )}
                    onOverridePrescriptionLock={() => {
                      setPrescriptionOverride(true);
                      const doc = activeCase?.treatment_setups?.[reviewArch];
                      const activeId = doc?.active_setup_id;
                      const record =
                        doc?.setups?.find((item) => item.setup_id === activeId) ??
                        doc?.setups?.[0];
                      const instanceId =
                        selectedFixtureTooth.toothRef ??
                        String(selectedFixtureTooth.instanceId);
                      if (activeCase && record?.setup_id != null && record.version != null) {
                        void api
                          .applyTreatmentSetup(activeCase.id, reviewArch, {
                            action: "refine",
                            setup_id: record.setup_id,
                            instance_id: instanceId,
                            expected_version: record.version,
                            override: true,
                            operation: "prescription_override",
                            comment: "Doctor override of prescription lock",
                            actor_role: "doctor",
                            coordinate_frame: setupCoordinateFrame,
                          })
                          .then((next) => setActiveCase(next))
                          .catch((err) => setError((err as Error).message));
                      }
                    }}
                    setupVersionLabel={setupVersionLabel}
                    coordinateFrameNote={
                      crownAxisAvailable
                        ? `Frame ${setupCoordinateFrame}`
                        : "Frame WORLD · crown axis unavailable"
                    }
                    geometricContactSummary={geometricContactSummary}
                    onDraftChange={handleDraftChange}
                    onApply={() => void handleApplyEdit()}
                    onCancel={handleCancelEdit}
                    onReset={handleResetTooth}
                    onToggleLocked={() =>
                      setDraftMovement((current) =>
                        current ? { ...current, locked: !current.locked } : current,
                      )
                    }
                    onToggleExcluded={() =>
                      setDraftMovement((current) =>
                        current ? { ...current, excluded: !current.excluded } : current,
                      )
                    }
                    onUndo={() => void handleUndo()}
                    onRedo={() => void handleRedo()}
                    canUndo={undoStack.length > 0}
                    canRedo={redoStack.length > 0}
                    geometricBounds={geometricBounds}
                    onGeometricBoundsChange={setGeometricBounds}
                    constraintNotice={error}
                    experienceMode={experienceMode}
                  />
                ) : (
                  <InspectionPanel
                    tooth={selectedFixtureTooth}
                    dentalIntelligence={dentalIntelligence}
                    draftMovement={draftMovement}
                    originalMovement={
                      workspace === "refinement"
                        ? (originalTooth?.movement ?? null)
                        : (currentProposalTooth?.movement ?? null)
                    }
                    isDirty={
                      draftMovement !== null &&
                      currentProposalTooth !== null &&
                      hasMovementChanges(draftMovement, currentProposalTooth.movement)
                    }
                    onDraftChange={handleDraftChange}
                    interactionState={toothInteractionState}
                    onApply={() => void handleApplyEdit()}
                    onCancel={handleCancelEdit}
                    onReset={handleResetTooth}
                    onToggleLocked={() =>
                      setDraftMovement((current) =>
                        current ? { ...current, locked: !current.locked } : current,
                      )
                    }
                    onToggleExcluded={() =>
                      setDraftMovement((current) =>
                        current ? { ...current, excluded: !current.excluded } : current,
                      )
                    }
                    onUndo={() => void handleUndo()}
                    onRedo={() => void handleRedo()}
                    canUndo={undoStack.length > 0}
                    canRedo={redoStack.length > 0}
                    embedded
                    geometricBounds={geometricBounds}
                    onGeometricBoundsChange={setGeometricBounds}
                    constraintNotice={error}
                  />
                )
              ) : null}
              {selectedMapKeys.length > 1 && treatmentAvailable && selectedTooth ? (
                <button
                  className="primary-button"
                  type="button"
                  data-testid="group-world-delta"
                  onClick={() => void handleApplyGroup()}
                  title="Same world delta on each eligible target. Locks and identity stay per tooth. Not anchorage."
                >
                  Apply target delta to each tooth
                </button>
              ) : null}
              {workspace === "refinement" && treatmentAvailable ? (
                <div className="cad-inspector-section">
                  <button
                    className="secondary-button"
                    onClick={handleResetAll}
                    disabled={reviewBundle.editHistory.length === 0}
                  >
                    Reset all edits
                  </button>
                </div>
              ) : null}
              {workspace === "refinement" ? (
                <details className="inspector-review-fold" data-testid="refinement-review-fold">
                  <summary>
                    IPR and attachment review
                    {reviewBundle.iprSites.length + reviewBundle.attachmentSites.length > 0
                      ? ` (${reviewBundle.iprSites.length + reviewBundle.attachmentSites.length})`
                      : ""}
                    . Review candidates, not prescriptions.
                  </summary>
                  <ProposalPanels
                    iprSites={reviewBundle.iprSites}
                    attachmentSites={reviewBundle.attachmentSites}
                    clinicalToolsFreshness={reviewBundle.clinicalTools?.freshness}
                    clinicalToolsNotes={reviewBundle.clinicalTools?.notes}
                    onIPRStatus={(siteId, status) => void handleIPRStatus(siteId, status)}
                    onIPRAmount={(siteId, amount) => void handleIPRAmount(siteId, amount)}
                    onAttachmentStatus={(siteId, status) =>
                      void handleAttachmentStatus(siteId, status)
                    }
                    onReset={() => void handleResetProposals()}
                  />
                </details>
              ) : null}
              {workspace === "validation" && treatmentAvailable ? (
                <ValidationReviewDesk
                  document={activeCase?.validation_document ?? null}
                  experienceMode={experienceMode}
                  selectedFindingId={selectedFindingId}
                  severityFilter={validationSeverityFilter}
                  onSeverityFilter={setValidationSeverityFilter}
                  onSelectFinding={handleSelectValidationFinding}
                  onAction={(request) => {
                    void handleValidation(request);
                  }}
                  onCorrect={(finding) => {
                    handleSelectValidationFinding(finding);
                    if (finding.area === "IPR" || finding.area === "Attachments") {
                      setWorkspace("staging");
                      setApplianceMode(
                        finding.area === "IPR" ? "ipr" : "attachment",
                      );
                    } else if (finding.area === "Setup" || finding.area === "Movement") {
                      setWorkspace("treatment-setup");
                    } else if (finding.area === "Staging") {
                      setWorkspace("staging");
                    }
                  }}
                />
              ) : null}
              {workspace === "validation" &&
              activeReviewStage &&
              experienceMode === "technical" ? (
                <details className="validation-technical-details" data-testid="validation-panel-fold">
                  <summary>Geometric stage checks</summary>
                  <ValidationPanel stage={activeReviewStage} bundle={reviewBundle} />
                </details>
              ) : null}
              {workspace === "production" && treatmentAvailable ? (
                <>
                  <FinalReviewDesk
                    document={activeCase?.final_review_document ?? null}
                    experienceMode={experienceMode}
                    selectedDomain={selectedFinalDomain}
                    onSelectDomain={(item) => {
                      setSelectedFinalDomain(item.id);
                      if (item.focusWorkspace !== "production") {
                        setWorkspace(item.focusWorkspace);
                      }
                      if (item.focusAppliance) {
                        setApplianceMode(item.focusAppliance);
                      }
                    }}
                    onAction={(request) => {
                      void handleFinalReview(request);
                    }}
                  />
                  <ExportDesk
                    caseId={activeCase?.id ?? null}
                    arch={reviewArch}
                    stageIndex={stageIndex}
                    manufacturing={activeCase?.manufacturing_document ?? null}
                    validation={activeCase?.validation_document ?? null}
                    finalReview={activeCase?.final_review_document ?? null}
                    lastManifest={lastExportManifest}
                    lastAudit={lastExportAudit}
                    preparing={exportPreparing}
                    exportAvailable={backendTreatment}
                    experienceMode={experienceMode}
                    onExport={() => void handleExportRequest()}
                    onReopen={() => void handleExportReopen()}
                    onReverify={() => void handleExportReverify()}
                  />
                  {experienceMode === "doctor" ? (
                    <details className="production-secondary-fold" data-testid="production-secondary-fold">
                      <summary>Manufacturing readiness</summary>
                      <ProductionDesk
                        caseId={activeCase?.id ?? null}
                        arch={reviewArch}
                        stageIndex={stageIndex}
                        manufacturing={activeCase?.manufacturing_document ?? null}
                        validation={activeCase?.validation_document ?? null}
                        bundle={reviewBundle}
                        experienceMode={experienceMode}
                        selectedItemId={selectedProductionItemId}
                        exportManifestOpen={exportManifestOpen}
                        onSelectItem={handleSelectProductionItem}
                        onToggleExportManifest={setExportManifestOpen}
                        onExport={() => void handleExportRequest()}
                        onPrepare={() =>
                          void handleManufacturing({
                            action: "prepare",
                            actor_role: "doctor",
                            arch: reviewArch,
                            stage_index: stageIndex,
                          })
                        }
                        onRecompute={() =>
                          void handleManufacturing({
                            action: "prepare",
                            actor_role: "doctor",
                            arch: reviewArch,
                            stage_index: stageIndex,
                          })
                        }
                      />
                    </details>
                  ) : (
                    <ProductionDesk
                      caseId={activeCase?.id ?? null}
                      arch={reviewArch}
                      stageIndex={stageIndex}
                      manufacturing={activeCase?.manufacturing_document ?? null}
                      validation={activeCase?.validation_document ?? null}
                      bundle={reviewBundle}
                      experienceMode={experienceMode}
                      selectedItemId={selectedProductionItemId}
                      exportManifestOpen={exportManifestOpen}
                      onSelectItem={handleSelectProductionItem}
                      onToggleExportManifest={setExportManifestOpen}
                      onExport={() => void handleExportRequest()}
                      onPrepare={() =>
                        void handleManufacturing({
                          action: "prepare",
                          actor_role: "doctor",
                          arch: reviewArch,
                          stage_index: stageIndex,
                        })
                      }
                      onRecompute={() =>
                        void handleManufacturing({
                          action: "prepare",
                          actor_role: "doctor",
                          arch: reviewArch,
                          stage_index: stageIndex,
                        })
                      }
                    />
                  )}
                </>
              ) : null}
            </>
          )}
            </>
          )}
          </div>
        </RightInspector>
      </WorkspaceContainer>
      {import.meta.env.MODE === "test" && (
        <>
          <span className="production-test-metadata">
            {reviewBundle.fixture ? "FIXTURE · not clinically valid" : ""}
          </span>
          {reviewBundle.fixture && (
            <>
              <span className="production-test-metadata">development treatment fixture</span>
              <span className="production-test-metadata">API engineering fixture</span>
            </>
          )}
          <span className="production-test-metadata">
            {!treatmentAvailable ? "Treatment plan unavailable" : ""}
          </span>
          <span className="production-test-metadata">
            {pipelineDiagnostic?.state === "model_unavailable"
              ? "Segmentation model unavailable"
              : ""}
          </span>
        </>
      )}
      {loadingPresentation ? (
        <CaseLoadingOverlay
          presentation={loadingPresentation}
          compact={!loadingCoversWorkspace(workspace)}
          onCancel={
            processingStatus?.stage_status === "PROCESSING" && processingStatus.job_id
              ? () => void handleCancelProcessing()
              : undefined
          }
        />
      ) : null}
      <ProfessionalSettingsModal open={settingsOpen} onOpenChange={setSettingsOpen} />
      <ConfirmDialog
        open={confirmNewCaseOpen}
        title="Start another case?"
        message="The current case stays in the session until you create a new one. Unsaved viewport edits may be cleared."
        confirmLabel="Create new case"
        cancelLabel="Cancel"
        onCancel={() => setConfirmNewCaseOpen(false)}
        onConfirm={() => {
          setConfirmNewCaseOpen(false);
          beginCreateCaseSurface();
        }}
      />
    </AppShell>
  </CadTooltipProvider>
  );

}

function readFileBuffer(file: File): Promise<ArrayBuffer> {
  if (typeof file.arrayBuffer === "function") return file.arrayBuffer();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.onerror = () => reject(reader.error ?? new Error("Unable to read uploaded STL"));
    reader.readAsArrayBuffer(file);
  });
}
