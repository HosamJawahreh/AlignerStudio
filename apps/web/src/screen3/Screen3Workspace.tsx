/**
 * Screen 3 treatment planning workspace (blueprint §9.1, §9.11): the composition mounted
 * by the application for format-2 treatment sessions.
 *
 * - It is the Screen 2 CAD shell continued: the same top bar, a floating tool rail, a
 *   dominant viewport with the arch selector and view cube, an inspector that appears only
 *   for a selection, and the stage timeline in the bottom transport.
 * - All state comes from the v2 treatment API through one `planningStore`; crowns come
 *   from the manifest + blob transport through the shared `GeometryCache`. The gingiva
 *   context is the accepted Verify base minus the session's Stage 0 crowns
 *   (`/geometry/context/{arch}`), presentation only.
 * - A closed Screen 2 base preview is used only while source-bound Verify Teeth context is
 *   unavailable; it remains visibly marked for review.
 * - Verify Teeth's Generate treatment plan normally prepares the session first
 *   (`preparePlan.ts`). Arriving without it, the workspace opens the case's session, or
 *   creates it once from the handed-over acceptance. An unchanged acceptance reopens the
 *   same session; a changed one leaves the session STALE_SOURCE and read-only. A legacy
 *   session is only archived on an explicit confirmation.
 * - Selection is by `tooth_ref` (viewport picks and the tooth chart). View presets, the
 *   view cube and the clinical orientation rotate the scene only; they never reach the
 *   store or a request. The tooth gizmo is shown only while the Movement tool is open.
 * - Session, version and review identities stay in data attributes for diagnostics.
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { ArchVisibilitySelector, type ArchVisibility } from "../workspace/ArchVisibilitySelector";
import {
  CadOperationLoader,
  indeterminateLoader,
  type CadOperationLoaderView,
} from "../workspace/CadOperationLoader";
import { CadShell } from "../workspace/CadShell";
import { CadTopBar } from "../workspace/CadTopBar";
import {
  ProfessionalSettingsModal,
  type TreatmentPlanSettings,
} from "../workspace/ProfessionalSettingsModal";
import { archSelectionCamera } from "../workspace/doctorViewCamera";
import {
  createScreen3Api,
  type ArchContextGeometry,
  type ExportAuthorization,
  type Screen3Api,
} from "./api";
import { clinicalMessage, openFailureMessage, toothLabels, toothNumber } from "./clinicalText";
import { AttachmentEditorPanel } from "./demo/demoPanels";
import {
  defaultAttachmentPose,
  type AttachmentShape,
  type AttachmentTransformMode,
  type DemoAttachment as ToothAttachment,
  type DemoIprMark as ScanFindingOverlay,
  type LiveGeometryThresholds,
} from "./demo/demoOverlays";
import { downloadBlob } from "./exportDownload";
import { validateAuthoritativeExportResponse } from "./exportGate";
import { IprAnalysisPanel } from "./IprAnalysisPanel";
import { iprAnalysisModel } from "./iprAnalysis";
import { ReviewCheckpoint } from "./ReviewCheckpoint";
import type { PoseScene } from "./scene/PoseScene";
import type { GeometryCache, SessionGeometry } from "./geometryCache";
import { HistoryControls } from "./HistoryControls";
import { NumericInspector } from "./NumericInspector";
import {
  createPlanningStore,
  mutationsAllowed,
  poseRefusal,
  usePlanningState,
  type PlanningStore,
} from "./planningStore";
import { sessionArchContext, sharedGeometry } from "./preparePlan";
import type { ClinicalBasis, ViewPreset } from "./scene/PoseScene";
import type { GizmoMode } from "./scene/ToothFrameGizmo";
import { Screen3Timeline } from "./Screen3Timeline";
import { Screen3Viewport, type Screen3ViewportProps, type ViewRequest } from "./Screen3Viewport";
import { ToolsPanel, type ToolId } from "./ToolsPanel";
import { InitialDiagnosticSummary } from "./InitialDiagnosticSummary";
import type { CaseToothIdentity } from "../workspace/toothIdentity";
import {
  resolveArchPresentationContext,
  type Screen3PresentationBase,
} from "./presentationBase";
import { currentFrameMatrix, dofIncrement, NUDGE_STEPS } from "./movement";
import type {
  Arch,
  FramesDocument,
  PlanDocument,
  StagingDocument,
  ToothFrameDocument,
  ToothRef,
} from "./types";
import { VALIDATION_STATUS } from "./ValidationIndicators";
import { stageTints, validationView } from "./validationStatus";
import { PRESENTATION_FIT_FILL } from "../viewer/workspace/fitTargets";
import "./screen3.css";

const LIVE_GEOMETRY_UPDATE_INTERVAL_MS = 50;
const FINDING_OVERLAY_ROOT = "demo-ipr-root";

function pairSeparationDirection(
  scene: PoseScene,
  finding: ScanFindingOverlay,
  target: ToothRef,
): THREE.Vector3 | null {
  scene.scene.updateMatrixWorld(true);
  const root = scene.scene.getObjectByName(FINDING_OVERLAY_ROOT);
  const group = root?.children.find(
    (child) => child.userData.findingKey === `${finding.kind ?? "contact"}|${finding.id}`,
  );
  const endpointA = group?.getObjectByName("finding-endpoint-a");
  const endpointB = group?.getObjectByName("finding-endpoint-b");
  const targetIsA = target === finding.a;
  const direction = new THREE.Vector3();
  if (endpointA && endpointB) {
    const pointA = endpointA.getWorldPosition(new THREE.Vector3());
    const pointB = endpointB.getWorldPosition(new THREE.Vector3());
    direction.copy(targetIsA ? pointA.sub(pointB) : pointB.sub(pointA));
  }
  if (direction.lengthSq() < 1e-8) {
    const targetMesh = scene.toothMesh(target);
    const otherMesh = scene.toothMesh(targetIsA ? finding.b : finding.a);
    if (!targetMesh || !otherMesh) return null;
    const targetCenter = new THREE.Box3().setFromObject(targetMesh).getCenter(new THREE.Vector3());
    const otherCenter = new THREE.Box3().setFromObject(otherMesh).getCenter(new THREE.Vector3());
    direction.copy(targetCenter.sub(otherCenter));
  }
  if (direction.lengthSq() < 1e-8) return null;
  return direction.normalize();
}

function directionInToothFrame(
  direction: THREE.Vector3,
  frame: Pick<ToothFrameDocument, "axes">,
  rotation: readonly [number, number, number, number],
): [number, number, number] {
  const currentFrame = currentFrameMatrix(frame, rotation);
  return [
    direction.x * currentFrame[0][0] +
      direction.y * currentFrame[1][0] +
      direction.z * currentFrame[2][0],
    direction.x * currentFrame[0][1] +
      direction.y * currentFrame[1][1] +
      direction.z * currentFrame[2][1],
    direction.x * currentFrame[0][2] +
      direction.y * currentFrame[1][2] +
      direction.z * currentFrame[2][2],
  ];
}

/** The accepted Screen 2 review the session is created from (read-only here). */
export interface AcceptedReviewSummary {
  case_id: string;
  review_sha256: string;
  acceptance?: { accepted_at?: string; author?: string } | null;
  teeth?: readonly unknown[];
}

export interface Screen3WorkspaceProps {
  caseId: string;
  caseLabel?: string;
  /** The current Screen 2 acceptance, when the user arrives from Verify Teeth. */
  acceptedReview?: AcceptedReviewSummary | null;
  /** Create a planning-only session from current segmentation without a Screen 2 draft preflight. */
  automaticPlanning?: boolean;
  identitySummary?: CaseToothIdentity | null;
  /** Closed, source-bound Screen 2 preview bases; presentation only and review required. */
  presentationBases?: Partial<Record<Arch, Screen3PresentationBase>>;
  /** Reads the server's accepted review; kept for callers, not used to create a plan. */
  loadAcceptedReview?: () => Promise<AcceptedReviewSummary | null>;
  /** Defaults to the v2 API at the application's API base URL. */
  api?: Screen3Api;
  geometryCache?: GeometryCache;
  onBack?: () => void;
  onNewCase?: () => void;
  /** Called once a format-2 session is loaded for the case. */
  onSessionLoaded?: (caseId: string) => void;
  viewport?: Pick<
    Screen3ViewportProps,
    "createRenderer" | "createGizmoControls" | "onSceneReady" | "onGizmoReady"
  >;
  validationPollMs?: number;
  /** Tool open on mount (tests and deep links); all closed by default. */
  initialTool?: ToolId | null;
  onOpenSettings?: () => void;
  settingsOpen?: boolean;
  onSettingsOpenChange?: (open: boolean) => void;
}

type GeometryStatus =
  | { state: "idle" }
  | { state: "loading"; sessionId: string }
  | { state: "ready"; geometry: SessionGeometry }
  | { state: "error"; sessionId: string; message: string };

type ArchContextState =
  | { state: "loading" }
  | { state: "ready"; geometry: ArchContextGeometry | null }
  | { state: "error" };

interface ContextState {
  sessionId: string | null;
  byArch: Partial<Record<Arch, ArchContextState>>;
}

function sameFindingReviewItems(
  current: readonly ScanFindingOverlay[],
  next: readonly ScanFindingOverlay[],
): boolean {
  return (
    current.length === next.length &&
    current.every((item, index) => {
      const candidate = next[index];
      return (
        item.id === candidate.id &&
        item.label === candidate.label &&
        item.kind === candidate.kind &&
        item.stageIndex === candidate.stageIndex &&
        (item.measurementMm == null
          ? candidate.measurementMm == null
          : candidate.measurementMm != null &&
            item.measurementMm.toFixed(2) === candidate.measurementMm.toFixed(2))
      );
    })
  );
}

function unitVector(value: unknown): number[] | null {
  if (!Array.isArray(value) || value.length !== 3) return null;
  return value.every((item) => typeof item === "number" && Number.isFinite(item))
    ? (value as number[])
    : null;
}

/** Clinical viewing basis from the session's arch frame (upper preferred). */
export function clinicalBasis(frames: FramesDocument | null): ClinicalBasis | null {
  const frame = frames?.arch_frames.upper ?? frames?.arch_frames.lower;
  const superior = unitVector(frame?.superior);
  const anterior = unitVector(frame?.anterior);
  return superior && anterior ? { superior, anterior } : null;
}

/** Same loader card as Screen 2's automatic steps, for opening and preparing the plan. */
function loaderView(title: string, headline: string, statusLine: string): CadOperationLoaderView {
  return indeterminateLoader(title, headline, statusLine);
}

export function Screen3Workspace({
  caseId,
  caseLabel,
  acceptedReview = null,
  automaticPlanning = false,
  identitySummary = null,
  presentationBases,
  api: injectedApi,
  geometryCache,
  onBack,
  onNewCase,
  onSessionLoaded,
  viewport,
  validationPollMs,
  initialTool,
  onOpenSettings,
  settingsOpen = false,
  onSettingsOpenChange,
}: Screen3WorkspaceProps) {
  const api = useMemo(() => injectedApi ?? createScreen3Api({ caseId }), [injectedApi, caseId]);
  const planning = useMemo(() => createPlanningStore(api), [api]);
  const cache = geometryCache ?? sharedGeometry();

  const phase = usePlanningState(planning, (state) => state.phase);
  const sessionId = usePlanningState(planning, (state) =>
    state.phase === "ready" ? (state.session?.session_id ?? null) : null,
  );
  const lastError = usePlanningState(planning, (state) => state.lastError);
  const mutating = usePlanningState(planning, (state) => state.mutating);
  const editable = usePlanningState(planning, mutationsAllowed);
  const hasPlan = usePlanningState(planning, (state) => state.plan !== null);

  useEffect(() => {
    void planning.open();
  }, [planning]);

  const loadedRef = useRef(onSessionLoaded);
  loadedRef.current = onSessionLoaded;
  useEffect(() => {
    if (sessionId) loadedRef.current?.(caseId);
  }, [sessionId, caseId]);

  const review = acceptedReview && acceptedReview.case_id === caseId ? acceptedReview : null;
  const createFor = (replaceExisting: boolean) => {
    if (automaticPlanning) {
      void planning.createSession({
        unitsConfirmedByDoctor: false,
        handoffMode: "automatic_review",
        replaceExisting,
      });
      return;
    }
    if (!review) return;
    void planning.createSession({
      expectedReviewSha256: review.review_sha256,
      unitsConfirmedByDoctor: true,
      replaceExisting,
    });
  };
  const autoCreated = useRef<string | null>(null);
  useEffect(() => {
    if (phase !== "no_session") return;
    if (automaticPlanning) {
      const key = `${caseId}|automatic-planning`;
      if (autoCreated.current === key) return;
      autoCreated.current = key;
      void planning.createSession({
        unitsConfirmedByDoctor: false,
        handoffMode: "automatic_review",
      });
      return;
    }
    if (!review) return;
    const key = `${caseId}|${review.review_sha256}`;
    if (autoCreated.current === key) return;
    autoCreated.current = key;
    if (review.acceptance) {
      void planning.createSession({
        expectedReviewSha256: review.review_sha256,
        unitsConfirmedByDoctor: true,
      });
    } else {
      void planning.createSession({
        expectedReviewSha256: review.review_sha256,
        unitsConfirmedByDoctor: false,
        handoffMode: "automatic_review",
      });
    }
  }, [phase, review, caseId, planning, automaticPlanning]);

  const [geometry, setGeometry] = useState<GeometryStatus>({ state: "idle" });
  const [geometryAttempt, setGeometryAttempt] = useState(0);
  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    setGeometry({ state: "loading", sessionId });
    cache.loadSession(api).then(
      (loaded) => {
        if (cancelled) return;
        if (loaded.sessionId !== sessionId) {
          setGeometry({ state: "error", sessionId, message: "geometry_session_mismatch" });
          return;
        }
        setGeometry({ state: "ready", geometry: loaded });
      },
      (error: unknown) => {
        if (cancelled) return;
        const message = error instanceof Error ? error.message : String(error);
        setGeometry({ state: "error", sessionId, message });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [api, cache, sessionId, geometryAttempt]);

  const arches = usePlanningState(planning, (state) =>
    (["upper", "lower"] as const)
      .filter((arch) => state.plan?.teeth.some((tooth) => tooth.arch === arch))
      .join(","),
  );
  const [context, setContext] = useState<ContextState>({ sessionId: null, byArch: {} });
  const [contextAttempt, setContextAttempt] = useState(0);
  useEffect(() => {
    const archesToLoad = arches ? (arches.split(",") as Arch[]) : [];
    setContext({
      sessionId,
      byArch: Object.fromEntries(archesToLoad.map((arch) => [arch, { state: "loading" }])),
    });
    if (!sessionId || !arches) return;
    let cancelled = false;
    for (const arch of archesToLoad) {
      sessionArchContext(cache, api, sessionId, arch).then(
        (loaded) =>
          !cancelled &&
          setContext((current) =>
            current.sessionId === sessionId
              ? {
                  ...current,
                  byArch: { ...current.byArch, [arch]: { state: "ready", geometry: loaded } },
                }
              : current,
          ),
        () =>
          !cancelled &&
          setContext((current) =>
            current.sessionId === sessionId
              ? { ...current, byArch: { ...current.byArch, [arch]: { state: "error" } } }
              : current,
          ),
      );
    }
    return () => {
      cancelled = true;
    };
  }, [api, cache, sessionId, arches, contextAttempt]);

  const saveStatus = phase !== "ready" ? null : editable ? "Saved" : "Read-only";
  const header = (
    <CadTopBar
      eyebrow="TREATMENT PLAN"
      caseName={caseLabel ?? "Case"}
      testId="screen3-topbar"
      caseTestId="screen3-case-label"
      newCaseTestId="screen3-new-case"
      status={
        saveStatus ? (
          <span
            className={`s3-save ${editable ? "" : "is-readonly"}`}
            data-testid="screen3-save-status"
          >
            {saveStatus}
          </span>
        ) : null
      }
      undoRedo={phase === "ready" ? <HistoryControls planning={planning} compact /> : <></>}
      onRequestNewCase={onNewCase}
    />
  );

  const createError = lastError?.operation === "create_session" ? lastError : null;
  let card: ReactNode;
  if (phase === "ready" && hasPlan) {
    return (
      <Root caseId={caseId} phase={phase}>
        <ReadyWorkspace
          planning={planning}
          caseLabel={caseLabel ?? "Case"}
          identitySummary={identitySummary}
          presentationBases={presentationBases}
          onNewCase={onNewCase}
          authorizeExport={() => api.authorizeExport()}
          exportPackage={(versionId, stageIndexes) => api.exportPackage(versionId, stageIndexes)}
          geometry={geometry}
          context={context}
          onRetryGeometry={() => setGeometryAttempt((n) => n + 1)}
          onRetryContext={() => setContextAttempt((n) => n + 1)}
          viewport={viewport}
          validationPollMs={validationPollMs}
          initialTool={initialTool ?? null}
          onOpenSettings={onOpenSettings}
          settingsOpen={settingsOpen}
          onSettingsOpenChange={onSettingsOpenChange}
          onReplace={review ? () => createFor(true) : undefined}
        />
      </Root>
    );
  } else if (phase === "no_session" && (review || automaticPlanning) && !createError) {
    card = (
      <div data-testid="screen3-preparing" role="status">
        <CadOperationLoader
          testIdPrefix="plan-prep"
          view={loaderView(
            "Generating treatment plan",
            automaticPlanning ? "Starting a planning draft" : "Starting from the accepted teeth",
            automaticPlanning
              ? "Stage 0 uses the current source-bound segmentation and needs clinical review."
              : "Stage 0 is the accepted teeth exactly as verified.",
          )}
        />
      </div>
    );
  } else if (phase === "no_session" || (phase === "legacy_session" && createError)) {
    const code = createError?.code ?? "screen2_acceptance_missing";
    card = (
      <StateCard testId="screen3-open-failed" role="alert" code={code}>
        <strong className="s3-state-title">The treatment plan could not be opened</strong>
        <p>{openFailureMessage(code)}</p>
        <div className="s3-actions">
          {onBack ? (
            <button
              type="button"
              className="secondary-button"
              data-testid="screen3-open-back"
              onClick={onBack}
            >
              Back to Verify Teeth
            </button>
          ) : null}
          {(review || automaticPlanning) && createError ? (
            <button
              type="button"
              className="primary-button"
              data-testid="screen3-open-retry"
              disabled={mutating === "create_session"}
              onClick={() => createFor(phase === "legacy_session")}
            >
              Try again
            </button>
          ) : null}
        </div>
      </StateCard>
    );
  } else if (phase === "legacy_session") {
    card = (
      <StateCard testId="screen3-legacy" role="dialog">
        <strong className="s3-state-title">This case has a plan from an earlier version</strong>
        <p>
          It cannot be edited here. Start a new plan from the accepted teeth; the earlier plan is
          archived, not deleted.
        </p>
        <div className="s3-actions">
          {onBack ? (
            <button type="button" className="secondary-button" onClick={onBack}>
              Back to Verify Teeth
            </button>
          ) : null}
          <button
            type="button"
            className="primary-button"
            data-testid="screen3-legacy-archive"
            disabled={!review || mutating === "create_session"}
            onClick={() => createFor(true)}
          >
            Archive and start new plan
          </button>
        </div>
        {!review ? <p className="s3-muted">Accept the teeth in Verify Teeth first.</p> : null}
      </StateCard>
    );
  } else if (phase === "unavailable" || phase === "error") {
    card = <Unavailable planning={planning} onBack={onBack} />;
  } else {
    card = (
      <div data-testid="screen3-loading" role="status">
        <CadOperationLoader
          testIdPrefix="plan-open"
          view={loaderView("Opening treatment plan", "Loading the plan", "")}
        />
      </div>
    );
  }

  return (
    <>
      <Root caseId={caseId} phase={phase}>
        <CadShell
          experienceMode="doctor"
          className="is-treatment-workspace is-viewport-first is-extreme-simple"
          header={header}
          toolRail={null}
          onOpenSettings={onOpenSettings}
          viewport={<div className="s3-stage s3-stage-empty">{card}</div>}
        />
      </Root>
      <ProfessionalSettingsModal
        open={settingsOpen}
        onOpenChange={onSettingsOpenChange ?? (() => undefined)}
      />
    </>
  );
}

function Root({ caseId, phase, children }: { caseId: string; phase: string; children: ReactNode }) {
  return (
    <section
      className="s3-root"
      data-testid="screen3-workspace"
      data-phase={phase}
      data-case-id={caseId}
      aria-label="Treatment planning"
    >
      {children}
    </section>
  );
}

function StateCard({
  testId,
  role,
  code,
  children,
}: {
  testId: string;
  role: "status" | "alert" | "dialog";
  code?: string;
  children: ReactNode;
}) {
  return (
    <div className="s3-state-card" role={role} data-testid={testId} data-code={code}>
      {children}
    </div>
  );
}

function Unavailable({ planning, onBack }: { planning: PlanningStore; onBack?: () => void }) {
  const session = usePlanningState(planning, (state) => state.session);
  const lastError = usePlanningState(planning, (state) => state.lastError);
  const code = lastError?.code ?? session?.state ?? "unavailable";
  return (
    <StateCard testId="screen3-unavailable" role="alert" code={code}>
      <strong className="s3-state-title">The treatment plan could not be opened</strong>
      <p>{openFailureMessage(code)}</p>
      <div className="s3-actions">
        {onBack ? (
          <button type="button" className="secondary-button" onClick={onBack}>
            Back to Verify Teeth
          </button>
        ) : null}
        <button
          type="button"
          className="primary-button"
          data-testid="screen3-retry"
          onClick={() => void planning.refresh()}
        >
          Try again
        </button>
      </div>
      <span hidden data-testid="screen3-unavailable-reasons">
        {(session?.status_reasons ?? []).join(",")}
      </span>
    </StateCard>
  );
}

function viewForArchSelection(view: ViewPreset): "front" | "upper" | "lower" {
  return view === "upper" || view === "lower" ? view : "front";
}

function ReadyWorkspace({
  planning,
  caseLabel,
  identitySummary,
  presentationBases,
  onNewCase,
  authorizeExport,
  exportPackage,
  geometry,
  context,
  onRetryGeometry,
  onRetryContext,
  viewport,
  validationPollMs,
  initialTool,
  onReplace,
  onOpenSettings,
  settingsOpen,
  onSettingsOpenChange,
}: {
  planning: PlanningStore;
  caseLabel: string;
  identitySummary: CaseToothIdentity | null;
  presentationBases?: Partial<Record<Arch, Screen3PresentationBase>>;
  onNewCase?: () => void;
  authorizeExport: () => Promise<ExportAuthorization>;
  exportPackage: (versionId: string, stageIndexes: number[]) => Promise<Blob>;
  geometry: GeometryStatus;
  context: ContextState;
  onRetryGeometry: () => void;
  onRetryContext: () => void;
  viewport?: Screen3WorkspaceProps["viewport"];
  validationPollMs?: number;
  initialTool: ToolId | null;
  onOpenSettings?: () => void;
  settingsOpen: boolean;
  onSettingsOpenChange?: (open: boolean) => void;
  /** Archive this plan and start one from the handed-over acceptance (explicit only). */
  onReplace?: () => void;
}) {
  const exportCaseId = usePlanningState(planning, (state) => state.caseId);
  const session = usePlanningState(planning, (state) => state.session);
  const plan = usePlanningState(planning, (state) => state.plan);
  const frames = usePlanningState(planning, (state) => state.frames);
  const staging = usePlanningState(planning, (state) => state.staging);
  const validation = usePlanningState(planning, (state) => state.validation);
  const [checkBusy, setCheckBusy] = useState(false);
  const reportCheckBusy = (busy: boolean) => {
    setCheckBusy((current) => (current === busy ? current : busy));
  };
  const selectionCount = usePlanningState(planning, (state) => state.selection.length);
  const editable = usePlanningState(planning, mutationsAllowed);
  const mutating = usePlanningState(planning, (state) => state.mutating);
  const [ghosts, setGhosts] = useState(false);
  const [advanced, setAdvanced] = useState(true);
  const [handle, setHandle] = useState<GizmoMode>("translate");
  const [arch, setArch] = useState<ArchVisibility>("both");
  const [viewRequest, setViewRequest] = useState<ViewRequest | null>({ preset: "front", nonce: 1 });
  const [activeView, setActiveView] = useState<ViewPreset>("front");
  const [confirmReplace, setConfirmReplace] = useState(false);
  const [openTool, setOpenTool] = useState<ToolId | null>(initialTool);
  const sceneRef = useRef<PoseScene | null>(null);
  const [sceneReady, setSceneReady] = useState(false);
  const [attachments, setAttachments] = useState<ToothAttachment[]>([]);
  const [attachmentShape, setAttachmentShape] = useState<AttachmentShape>("rectangular");
  const [attachmentHandle, setAttachmentHandle] = useState<AttachmentTransformMode>("translate");
  const [selectedAttachmentId, setSelectedAttachmentId] = useState<string | null>(null);
  const poseUnsubscribeRef = useRef<(() => void) | null>(null);
  const liveOverlayUpdatedAtRef = useRef(0);
  const liveOverlayTimerRef = useRef<number | null>(null);
  const liveGeometryScanCancelRef = useRef<(() => void) | null>(null);
  const pendingLiveToothRefsRef = useRef(new Set<ToothRef>());
  const pendingCommittedLiveToothRefsRef = useRef(new Map<ToothRef, string>());
  const syncLiveOverlaysRef = useRef<
    (scene: PoseScene, movedTeeth: readonly ToothRef[] | null, clearLiveGeometry?: boolean) => void
  >(() => {});
  const liveFindingsRef = useRef<ScanFindingOverlay[]>([]);
  const liveGeometryFindingsRef = useRef<ScanFindingOverlay[]>([]);
  // Once a tooth is moved in the viewport, validator findings for pairs containing that
  // tooth describe the old pose. Keep those pairs masked until the stage/revision refreshes.
  const livePreviewedToothRefsRef = useRef(new Set<ToothRef>());
  const toothRefsRef = useRef<string[]>([]);
  const thresholdsRef = useRef<LiveGeometryThresholds>({
    proximityMm: 1,
    contactMm: 0.001,
    collisionMm: 0,
  });
  const attachmentsRef = useRef<ToothAttachment[]>(attachments);
  const selectedAttachmentRef = useRef<string | null>(selectedAttachmentId);
  const labelForRef = useRef<(ref: string) => string>((ref) => ref);
  attachmentsRef.current = attachments;
  selectedAttachmentRef.current = selectedAttachmentId;
  const [exportRejected, setExportRejected] = useState<string | null>(null);
  const [exportAuthorization, setExportAuthorization] = useState<{
    status: "checking" | "allowed" | "blocked" | "error";
    response: ExportAuthorization | null;
  }>({ status: "checking", response: null });
  const exportRequestRef = useRef(0);
  const authorizeExportRef = useRef(authorizeExport);
  authorizeExportRef.current = authorizeExport;
  const selection = usePlanningState(planning, (state) => state.selection);
  const stageIndex = usePlanningState(planning, (state) => state.stageIndex);
  const [showToothNumbers, setShowToothNumbers] = useState(true);

  const contextLoading =
    !session ||
    context.sessionId !== session.session_id ||
    (plan?.teeth ?? []).some(
      (tooth) => !context.byArch[tooth.arch] || context.byArch[tooth.arch]?.state === "loading",
    );
  const sourceScanSha256ByArch = useMemo(() => {
    const rawBindings = session?.source?.bindings;
    if (typeof rawBindings !== "object" || rawBindings === null) return {};
    const bindings = rawBindings as Record<string, unknown>;
    const hashes: Partial<Record<Arch, string>> = {};
    for (const arch of ["upper", "lower"] as const) {
      const rawBinding = bindings[arch];
      if (typeof rawBinding !== "object" || rawBinding === null) continue;
      const hash = (rawBinding as Record<string, unknown>).source_scan_sha256;
      if (typeof hash === "string") hashes[arch] = hash;
    }
    return hashes;
  }, [session]);
  const labels = useMemo(
    () => toothLabels(plan?.teeth, identitySummary, sourceScanSha256ByArch),
    [plan, identitySummary, sourceScanSha256ByArch],
  );
  const basis = useMemo(() => clinicalBasis(frames), [frames]);
  const view = useMemo(
    () => validationView({ session, staging, validation }),
    [session, staging, validation],
  );
  const iprModel = useMemo(() => iprAnalysisModel(view, plan?.teeth ?? []), [view, plan?.teeth]);
  useEffect(() => {
    if (!plan || !session || !staging) {
      exportRequestRef.current += 1;
      setExportAuthorization({
        status: "blocked",
        response: null,
      });
      return;
    }
    const requestId = ++exportRequestRef.current;
    const key = {
      caseId: exportCaseId,
      sessionId: session?.session_id ?? "",
      versionId: plan?.version_id ?? "",
      stagingId: staging?.staging_id ?? "",
    };
    setExportAuthorization({ status: "checking", response: null });
    void authorizeExportRef.current().then(
      (response) => {
        if (exportRequestRef.current !== requestId) return;
        const current = planning.getState();
        const matchesCurrent =
          current.session?.session_id === key.sessionId &&
          current.plan?.version_id === key.versionId &&
          current.staging?.staging_id === key.stagingId;
        const authorityState = validateAuthoritativeExportResponse(response, key);
        if (!matchesCurrent || authorityState === "stale") {
          setExportAuthorization({ status: "blocked", response: null });
          setExportRejected("The treatment revision changed. Recheck export status.");
          return;
        }
        setExportAuthorization({
          status: authorityState === "allowed" ? "allowed" : "blocked",
          response,
        });
      },
      (error) => {
        if (exportRequestRef.current !== requestId) return;
        setExportAuthorization({ status: "error", response: null });
        setExportRejected(error instanceof Error ? error.message : "Export status unavailable.");
      },
    );
  }, [exportCaseId, plan, session, staging, validation, mutating, planning]);
  const teethLoading = geometry.state === "loading" || geometry.state === "idle";
  const checking =
    checkBusy || view.state === "pending" || view.state === "running" || view.state === "loading";
  const activity = teethLoading
    ? {
        id: "plan-load",
        title: "Opening treatment plan",
        headline: "Loading verified teeth",
        statusLine: "Loading the accepted tooth geometry…",
      }
    : checking
      ? { id: "plan-check", title: "Checking the plan", headline: "Contacts and collisions" }
      : null;
  const activityLoader = activity ? (
    <div
      className={activity.id === "plan-load" ? "s3-load-overlay" : undefined}
      data-testid={activity.id === "plan-load" ? "screen3-geometry-loading" : "screen3-activity"}
      role="status"
      aria-busy={activity.id === "plan-load" || undefined}
    >
      <CadOperationLoader
        testIdPrefix={activity.id}
        view={indeterminateLoader(
          activity.title,
          activity.headline,
          "statusLine" in activity ? activity.statusLine : null,
        )}
      />
    </div>
  ) : null;
  const tints = useMemo(() => stageTints(view, stageIndex), [view, stageIndex]);
  const [liveFindingCounts, setLiveFindingCounts] = useState<{
    contact: number;
    proximity: number;
    collision: number;
  } | null>(null);
  const [findingReviewItems, setFindingReviewItems] = useState<ScanFindingOverlay[]>([]);
  const [reviewingFinding, setReviewingFinding] = useState<ScanFindingOverlay | null>(null);
  const [movementStepMm, setMovementStepMm] = useState<number>(NUDGE_STEPS.mm[1]);
  void liveFindingCounts;
  const [findingMovementNotice, setFindingMovementNotice] = useState<{
    kind: "success" | "error" | "pending";
    text: string;
  } | null>(null);
  void findingMovementNotice;
  const liveFindings = useMemo(() => {
    const stage = view.stages.find((item) => item.index === stageIndex);
    return (stage?.findings ?? [])
      .filter(
        (item) => item.kind === "collision" || item.kind === "contact" || item.kind === "proximity",
      )
      .map((item): ScanFindingOverlay => {
        const [a, b] = [item.toothA, item.toothB].sort();
        const kind =
          item.kind === "collision"
            ? "collision"
            : item.kind === "contact"
              ? "contact"
              : "proximity";
        const labelOf = (ref: string) => {
          const label = labels.get(ref);
          return label ? `FDI ${label}` : ref;
        };
        return {
          id: `${kind}:${a}|${b}`,
          a,
          b,
          label: `${labelOf(a)} – ${labelOf(b)}`,
          measurementMm: item.value,
          kind,
          origin: "validator",
          stageIndex,
        };
      });
  }, [view, stageIndex, plan, labels]);
  liveFindingsRef.current = liveFindings;
  toothRefsRef.current = plan?.teeth.map((item) => item.tooth_ref) ?? [];
  thresholdsRef.current = {
    proximityMm: view.thresholds?.proximity ?? 1,
    contactMm: view.thresholds?.contact ?? 0.001,
    collisionMm: view.thresholds?.collision ?? 0,
  };
  labelForRef.current = (ref) => {
    const label = labels.get(ref);
    return label ? `FDI ${label}` : ref;
  };
  const activeStageFindings =
    view.state === "current"
      ? (view.stages.find((item) => item.index === stageIndex)?.findings ?? [])
      : [];
  const activeContactCount = activeStageFindings.filter((item) => item.kind === "contact").length;
  const activeProximityCount = activeStageFindings.filter(
    (item) => item.kind === "proximity",
  ).length;
  void activeContactCount;
  void activeProximityCount;
  const activeCollisionCount = activeStageFindings.filter(
    (item) => item.kind === "collision",
  ).length;
  void activeCollisionCount;
  syncLiveOverlaysRef.current = (_scene, movedTeeth, clearLiveGeometry = false) => {
    const baseline = liveFindingsRef.current;
    const updatedRefs = movedTeeth ?? [];
    if (clearLiveGeometry) {
      liveGeometryFindingsRef.current = [];
      livePreviewedToothRefsRef.current.clear();
    }
    if (updatedRefs.length > 0) {
      const updatedSet = new Set(updatedRefs);
      for (const toothRef of updatedSet) livePreviewedToothRefsRef.current.add(toothRef);
      liveGeometryFindingsRef.current = liveGeometryFindingsRef.current.filter(
        (item) => !updatedSet.has(item.a) && !updatedSet.has(item.b),
      );
    }
    const previewed = livePreviewedToothRefsRef.current;
    const currentBaseline = baseline.filter((item) => !previewed.has(item.a) && !previewed.has(item.b));
    const unique = [
      ...new Map(
        [...currentBaseline, ...liveGeometryFindingsRef.current].map((item) => [item.id, item]),
      ).values(),
    ];
    const nextCounts = {
      contact: unique.filter((item) => item.kind === "contact").length,
      proximity: unique.filter((item) => item.kind === "proximity").length,
      collision: unique.filter((item) => item.kind === "collision").length,
    };
    setLiveFindingCounts((current) =>
      current?.contact === nextCounts.contact &&
      current.proximity === nextCounts.proximity &&
      current.collision === nextCounts.collision
        ? current
        : nextCounts,
    );
    setFindingReviewItems((current) =>
      sameFindingReviewItems(current, unique) ? current : unique,
    );
    // IPR/collision scan overlays are intentionally hidden while S8 workspace presentation is refined.
  };
  const refreshCommittedLiveFindings = (scene: PoseScene) => {
    const sessionId = planning.getState().session?.session_id;
    const movedTeeth = [...pendingCommittedLiveToothRefsRef.current.entries()]
      .filter(
        ([, pendingSessionId]) =>
          pendingSessionId === sessionId && scene.loadedSessionId === sessionId,
      )
      .map(([toothRef]) => toothRef);
    pendingCommittedLiveToothRefsRef.current.clear();
    for (const toothRef of movedTeeth) syncLiveOverlaysRef.current(scene, [toothRef]);
  };
  const canNudgeFindingTooth = (toothRef: ToothRef) => {
    const current = planning.getState();
    return (
      mutationsAllowed(current) &&
      current.mutating === null &&
      current.frames?.tooth_frames[toothRef] !== undefined &&
      poseRefusal(current, toothRef) === null
    );
  };
  const nudgeFindingTooth = async (toothRef: ToothRef, direction: 1 | -1) => {
    const current = planning.getState();
    const frame = current.frames?.tooth_frames[toothRef];
    const refusal = poseRefusal(current, toothRef);
    if (!mutationsAllowed(current) || !current.plan || !frame || refusal) {
      setFindingMovementNotice({
        kind: "error",
        text: clinicalMessage(refusal ?? "mutations_not_allowed"),
      });
      return;
    }
    if (current.mutating !== null) {
      setFindingMovementNotice({
        kind: "error",
        text: "Wait for the current plan update to finish before moving another tooth.",
      });
      return;
    }

    const amount = direction * movementStepMm;
    const increment = dofIncrement("extrusion_mm", amount, {
      mesialSign: frame.mesial_sign,
      rotationSign: current.plan.convention_config.rotation_sign,
    });
    const label = labelForRef.current(toothRef);
    setFindingMovementNotice({ kind: "pending", text: `Saving ${label} movement…` });
    try {
      const outcome = await planning.incrementEdit(
        toothRef,
        increment.rotation_wxyz,
        increment.translation_mm,
        "nudge",
      );
      if (outcome.status === "committed") {
        const directionLabel = direction > 0 ? "extrusion" : "intrusion";
        setFindingMovementNotice({
          kind: "success",
          text: `Saved ${label} ${directionLabel} by ${movementStepMm.toFixed(2)} mm.`,
        });
        pendingCommittedLiveToothRefsRef.current.set(toothRef, current.session?.session_id ?? "");
        const scene = sceneRef.current;
        if (scene) {
          window.requestAnimationFrame(() => {
            window.requestAnimationFrame(() => {
              const currentScene = sceneRef.current;
              if (currentScene) refreshCommittedLiveFindings(currentScene);
            });
          });
        }
      } else if (outcome.status === "conflict") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage("version_conflict"),
        });
      } else if (outcome.status === "rejected") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage(outcome.error.code),
        });
      } else if (outcome.status === "refused") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage(outcome.reason),
        });
      } else {
        setFindingMovementNotice({
          kind: "error",
          text: "The movement was not saved to the treatment plan.",
        });
      }
    } catch (error) {
      setFindingMovementNotice({
        kind: "error",
        text: error instanceof Error ? error.message : "The movement could not be saved.",
      });
    }
  };
  void canNudgeFindingTooth;
  void nudgeFindingTooth;
  const moveFindingAlongPair = async (
    finding: ScanFindingOverlay,
    toothRef: ToothRef,
    direction: "away" | "toward",
  ) => {
    const current = planning.getState();
    const frame = current.frames?.tooth_frames[toothRef];
    const tooth = current.plan?.teeth.find((item) => item.tooth_ref === toothRef);
    const refusal = poseRefusal(current, toothRef);
    if (!mutationsAllowed(current) || !current.plan || !frame || !tooth || refusal) {
      setFindingMovementNotice({
        kind: "error",
        text: clinicalMessage(refusal ?? "mutations_not_allowed"),
      });
      return;
    }
    if (current.mutating !== null) {
      setFindingMovementNotice({
        kind: "error",
        text: "Wait for the current plan update to finish before moving another tooth.",
      });
      return;
    }
    const scene = sceneRef.current;
    const awayVector = scene ? pairSeparationDirection(scene, finding, toothRef) : null;
    if (!awayVector) {
      setFindingMovementNotice({
        kind: "error",
        text: "The measured contact direction is unavailable. Refresh the scan findings before moving this tooth.",
      });
      return;
    }

    const amount = (direction === "away" ? 1 : -1) * movementStepMm;
    const localDirection = directionInToothFrame(awayVector, frame, tooth.pose.rotation_wxyz);
    const translationMm: [number, number, number] = [
      localDirection[0] * amount,
      localDirection[1] * amount,
      localDirection[2] * amount,
    ];
    const label = labelForRef.current(toothRef);
    const otherLabel = labelForRef.current(toothRef === finding.a ? finding.b : finding.a);
    setFindingMovementNotice({ kind: "pending", text: `Saving ${label} movement…` });
    try {
      const outcome = await planning.incrementEdit(toothRef, [1, 0, 0, 0], translationMm, "nudge");
      if (outcome.status === "committed") {
        setFindingMovementNotice({
          kind: "success",
          text: `Saved ${label} movement ${direction} from ${otherLabel} by ${movementStepMm.toFixed(2)} mm.`,
        });
        pendingCommittedLiveToothRefsRef.current.set(toothRef, current.session?.session_id ?? "");
        window.requestAnimationFrame(() => {
          window.requestAnimationFrame(() => {
            const currentScene = sceneRef.current;
            if (currentScene) refreshCommittedLiveFindings(currentScene);
          });
        });
      } else if (outcome.status === "conflict") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage("version_conflict"),
        });
      } else if (outcome.status === "rejected") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage(outcome.error.code),
        });
      } else if (outcome.status === "refused") {
        setFindingMovementNotice({
          kind: "error",
          text: clinicalMessage(outcome.reason),
        });
      } else {
        setFindingMovementNotice({
          kind: "error",
          text: "The movement was not saved to the treatment plan.",
        });
      }
    } catch (error) {
      setFindingMovementNotice({
        kind: "error",
        text: error instanceof Error ? error.message : "The movement could not be saved.",
      });
    }
  };
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    syncLiveOverlaysRef.current(scene, null);
  }, [attachments, liveFindings, selectedAttachmentId, selection, sceneReady]);
  useEffect(() => {
    liveGeometryScanCancelRef.current?.();
    liveGeometryScanCancelRef.current = null;
    if (!sceneReady) return;
    const scene = sceneRef.current;
    if (!scene) return;
    liveGeometryFindingsRef.current = [];
    syncLiveOverlaysRef.current(scene, null, true);
    // The pairwise triangle scan belongs to Screen 2 validation. Screen 3 only
    // displays revision-bound findings and updates a moved tooth on demand.
    return;
  }, [
    sceneReady,
    stageIndex,
    arch,
    session?.session_id,
    plan?.version_id,
    staging?.staging_id,
    view.thresholds?.proximity,
    view.thresholds?.contact,
    view.thresholds?.collision,
  ]);
  const archVisible = useMemo<Record<Arch, boolean>>(
    () => ({ upper: arch !== "lower", lower: arch !== "upper" }),
    [arch],
  );
  const { archContext, invalidBaseArches, visibleBaseArches } = useMemo(() => {
    const byArch: Partial<Record<Arch, ArchContextGeometry | null>> = {};
    const invalid: Arch[] = [];
    const previewOnly: Arch[] = [];
    for (const arch of ["upper", "lower"] as const) {
      const loaded = context.byArch[arch]?.state === "ready" ? context.byArch[arch].geometry : null;
      const base = presentationBases?.[arch];
      const resolved = resolveArchPresentationContext(loaded, base);
      byArch[arch] = resolved.geometry;
      if (resolved.previewUsed) previewOnly.push(arch);
      if (resolved.invalid) invalid.push(arch);
    }
    return { archContext: byArch, invalidBaseArches: invalid, visibleBaseArches: previewOnly };
  }, [context, presentationBases]);

  if (!session || !plan) return null;
  const loadedGeometry = geometry.state === "ready" ? geometry.geometry : null;
  const planArches = (["upper", "lower"] as const).filter((item) =>
    plan.teeth.some((tooth) => tooth.arch === item),
  );
  const contextFailed = planArches.some((item) => context.byArch[item]?.state === "error");
  const contextUnavailable = planArches.some(
    (item) => context.byArch[item]?.state === "ready" && context.byArch[item]?.geometry === null,
  );
  if (contextLoading && !contextFailed) {
    return (
      <div className="s3-stage s3-stage-empty" data-testid="screen3-context-loading" role="status">
        <CadOperationLoader
          testIdPrefix="plan-context"
          view={loaderView("Opening treatment plan", "Loading prepared arches", "")}
        />
      </div>
    );
  }
  const showView = (preset: ViewPreset) => {
    setActiveView(preset);
    setViewRequest((current) => ({ preset, nonce: (current?.nonce ?? 0) + 1 }));
  };
  // Movement edits the target, so opening it shows the target stage (UI state only).
  const labelFor = (ref: string) => {
    const tooth = plan.teeth.find((item) => item.tooth_ref === ref);
    return labels.get(ref) ?? (tooth ? toothNumber(tooth) : ref);
  };
  const selectedOne = selection.length === 1 ? selection[0] : null;
  const visibleFindings =
    reviewingFinding &&
    !findingReviewItems.some(
      (item) => item.id === reviewingFinding.id && item.stageIndex === reviewingFinding.stageIndex,
    )
      ? [reviewingFinding, ...findingReviewItems]
      : findingReviewItems;
  void moveFindingAlongPair;
  void visibleFindings;
  const exportPlan = async () => {
    const state = planning.getState();
    try {
      const authorization = await authorizeExportRef.current();
      const current = planning.getState();
      const authorityState = validateAuthoritativeExportResponse(authorization, {
        caseId: exportCaseId,
        sessionId: state.session?.session_id ?? "",
        versionId: state.plan?.version_id ?? "",
        stagingId: state.staging?.staging_id ?? "",
      });
      if (
        authorityState !== "allowed" ||
        authorization.case_id !== state.plan?.case_id ||
        authorization.session_id !== state.session?.session_id ||
        authorization.version_id !== state.plan?.version_id ||
        authorization.staging_id !== state.staging?.staging_id ||
        authorization.session_id !== current.session?.session_id ||
        authorization.version_id !== current.plan?.version_id ||
        authorization.staging_id !== current.staging?.staging_id ||
        !authorization.allowed ||
        authorization.package_generated ||
        authorization.stage_indexes.length === 0
      ) {
        throw new Error(authorization.message || "export_not_authorized");
      }
      setExportAuthorization({ status: "allowed", response: authorization });
      const archive = await exportPackage(authorization.version_id, authorization.stage_indexes);
      downloadBlob("alignerstudio-treatment-plan.zip", new Uint8Array(await archive.arrayBuffer()));
    } catch (error) {
      setExportRejected(error instanceof Error ? error.message : "Export failed.");
    }
  };
  const changeTool = (tool: ToolId | null) => {
    setOpenTool(tool);
    const count = planning.getState().staging?.stage_count ?? 0;
    if (tool === "movement" && count > 0) planning.setStageIndex(count - 1);
  };
  const chooseArch = (next: ArchVisibility) => {
    setArch(next);
    const camera = archSelectionCamera(viewForArchSelection(activeView), next);
    if (camera) showView(camera === "three_quarter" ? "home" : camera);
  };
  const backendExportReason =
    exportAuthorization.status === "allowed"
      ? "allowed"
      : exportAuthorization.status === "checking"
        ? "loading"
        : exportAuthorization.status === "error"
          ? "failed"
          : (exportAuthorization.response?.reason ?? "not_checked");
  const backendExportMessage =
    exportAuthorization.status === "allowed"
      ? "Backend prerequisites satisfied. No package exists until export succeeds."
      : exportAuthorization.status === "checking"
        ? "Checking export prerequisites with the treatment service."
        : exportAuthorization.status === "error"
          ? (exportRejected ?? "Export status unavailable.")
          : (exportAuthorization.response?.message ?? "Export status is unavailable.");
  const header = (
    <CadTopBar
      eyebrow="TREATMENT PLAN"
      caseName={caseLabel}
      testId="screen3-topbar"
      caseTestId="screen3-case-label"
      newCaseTestId="screen3-new-case"
      status={
        <span
          className={`s3-save ${editable ? "" : "is-readonly"}`}
          data-testid="screen3-save-status"
        >
          {editable ? "Saved" : "Read-only"}
        </span>
      }
      undoRedo={<HistoryControls planning={planning} compact />}
      center={
        <ReviewCheckpoint
          planning={planning}
          pollMs={validationPollMs}
          onBusyChange={reportCheckBusy}
          onNavigateFinding={(toothA, toothB, stageIndex) => {
            planning.setStageIndex(stageIndex);
            planning.select([toothA, toothB]);
          }}
        />
      }
      extra={
        <>
          <button
            type="button"
            className="primary-button"
            data-testid="screen3-export"
            data-export-reason={backendExportReason}
            disabled={exportAuthorization.status !== "allowed"}
            title={
              exportAuthorization.status === "allowed"
                ? "Request the server-generated treatment package"
                : backendExportMessage
            }
            onClick={() => {
              setExportRejected(null);
              void exportPlan();
            }}
          >
            Export
          </button>
        </>
      }
      onRequestNewCase={onNewCase}
    />
  );

  return (
    <div
      className="s3-ready"
      data-testid="screen3-ready"
      data-session-id={session.session_id ?? ""}
      data-head-version-id={session.head_version_id ?? ""}
      data-review-sha256={String(session.source?.review_sha256 ?? "")}
      data-status={session.status ?? ""}
      data-clinical-validation={session.clinical_validation ?? ""}
      data-open-tool={openTool ?? ""}
      data-advanced={
        advanced && openTool === "staging" && (staging?.stage_count ?? 0) > 1 ? "true" : "false"
      }
    >
      <CadShell
        experienceMode="doctor"
        className="is-treatment-workspace is-viewport-first is-extreme-simple"
        header={header}
        toolRail={
          <ToolsPanel
            planning={planning}
            gizmoMode={handle}
            onGizmoMode={setHandle}
            ghosts={ghosts}
            onGhosts={setGhosts}
            advanced={advanced}
            onAdvanced={setAdvanced}
            tints={tints}
            validationStatus={VALIDATION_STATUS[view.state]}
            open={openTool}
            onOpenChange={changeTool}
            diagnosticSummary={
              <InitialDiagnosticSummary plan={plan} identity={identitySummary} editable={editable} />
            }
            ipr={
              <IprAnalysisPanel
                planning={planning}
                model={iprModel}
                stageIndex={stageIndex}
                editable={editable}
                validationBusy={checking}
                liveFindings={findingReviewItems.filter((item) => item.origin === "live_geometry")}
                onReviewPair={() => changeTool("movement")}
              />
            }
            attachments={
              <AttachmentEditorPanel
                toothLabel={selectedOne ? labelFor(selectedOne) : null}
                canPlace={selectedOne !== null && Boolean(sceneRef.current?.toothMesh(selectedOne))}
                shape={attachmentShape}
                onShape={setAttachmentShape}
                onPlace={() => {
                  if (!selectedOne) return;
                  const pose = defaultAttachmentPose(sceneRef.current, selectedOne);
                  if (!pose) return;
                  const id = `attachment-${globalThis.crypto?.randomUUID?.() ?? Date.now()}`;
                  setAttachments((current) => [
                    ...current,
                    {
                      id,
                      toothRef: selectedOne,
                      label: labelFor(selectedOne),
                      shape: attachmentShape,
                      position: pose.position,
                      quaternion: pose.quaternion,
                      scale: [1, 1, 1],
                      offset: [0, 0, 0],
                      turnDeg: 0,
                    },
                  ]);
                  setSelectedAttachmentId(id);
                }}
                attachments={attachments}
                onNudge={(id, axis, delta) =>
                  setAttachments((current) =>
                    current.map((item) => {
                      if (item.id !== id) return item;
                      if (item.position) {
                        const position: [number, number, number] = [...item.position];
                        position[axis] += delta;
                        return { ...item, position };
                      }
                      const offset: [number, number, number] = [...item.offset];
                      offset[axis] += delta;
                      return { ...item, offset };
                    }),
                  )
                }
                onTurn={(id, delta) =>
                  setAttachments((current) =>
                    current.map((item) =>
                      item.id === id
                        ? item.quaternion
                          ? {
                              ...item,
                              quaternion: (() => {
                                const q = new THREE.Quaternion(...item.quaternion!);
                                q.multiply(
                                  new THREE.Quaternion().setFromAxisAngle(
                                    new THREE.Vector3(0, 0, 1),
                                    (delta * Math.PI) / 180,
                                  ),
                                );
                                return [q.x, q.y, q.z, q.w] as [number, number, number, number];
                              })(),
                            }
                          : { ...item, turnDeg: item.turnDeg + delta }
                        : item,
                    ),
                  )
                }
                onRemove={(id) => {
                  setAttachments((current) => current.filter((item) => item.id !== id));
                  setSelectedAttachmentId((current) => (current === id ? null : current));
                }}
                selectedId={selectedAttachmentId}
                onSelect={setSelectedAttachmentId}
                mode={attachmentHandle}
                onMode={setAttachmentHandle}
                simulatedPreview={false}
              />
            }
            validation={null}
            history={null}
          />
        }
        onOpenSettings={onOpenSettings}
        viewport={
          <div className="s3-stage">
            <Screen3Viewport
              fitFill={PRESENTATION_FIT_FILL.treatmentPlan}
              planning={planning}
              geometry={loadedGeometry}
              ghostsVisible={ghosts}
              gizmoMode={openTool === "movement" ? handle : null}
              attachmentGizmoMode={openTool === "attachments" ? attachmentHandle : null}
              attachmentSelectedId={selectedAttachmentId}
              onAttachmentTransform={(id, position, quaternion, scale) =>
                setAttachments((current) =>
                  current.map((item) =>
                    item.id === id ? { ...item, position, quaternion, scale } : item,
                  ),
                )
              }
              context={archContext}
              basis={basis}
              archVisible={archVisible}
              findings={tints}
              viewRequest={viewRequest}
              onViewChange={setActiveView}
              labels={labels}
              showToothNumbers={showToothNumbers}
              onToggleToothNumbers={() => setShowToothNumbers(!showToothNumbers)}
              deferBvh
              createRenderer={viewport?.createRenderer}
              createGizmoControls={viewport?.createGizmoControls}
              onGizmoReady={viewport?.onGizmoReady}
              onAttachmentPick={(id) => {
                setSelectedAttachmentId(id);
                if (id) setOpenTool("attachments");
              }}
              onSceneReady={(scene) => {
                poseUnsubscribeRef.current?.();
                poseUnsubscribeRef.current = null;
                liveGeometryScanCancelRef.current?.();
                liveGeometryScanCancelRef.current = null;
                if (liveOverlayTimerRef.current !== null) {
                  window.clearTimeout(liveOverlayTimerRef.current);
                  liveOverlayTimerRef.current = null;
                }
                pendingLiveToothRefsRef.current.clear();
                if (scene) {
                  liveOverlayUpdatedAtRef.current = 0;
                  liveGeometryFindingsRef.current = [];
                  sceneRef.current = scene;
                  setSceneReady(true);
                  poseUnsubscribeRef.current = scene.onPoseChange((movedTooth) => {
                    if (movedTooth) {
                      // Pose changes invalidate displayed revision-bound findings. Geometry
                      // analysis runs on explicit validation, never in the pointer handler.
                      liveGeometryScanCancelRef.current?.();
                      liveGeometryScanCancelRef.current = null;
                      const now = performance.now();
                      const elapsed = now - liveOverlayUpdatedAtRef.current;
                      if (liveOverlayTimerRef.current !== null) {
                        if (elapsed < LIVE_GEOMETRY_UPDATE_INTERVAL_MS) {
                          pendingLiveToothRefsRef.current.add(movedTooth);
                          return;
                        }
                        window.clearTimeout(liveOverlayTimerRef.current);
                        liveOverlayTimerRef.current = null;
                      }
                      pendingLiveToothRefsRef.current.add(movedTooth);
                      const flushPendingMovedTeeth = function flushPendingMovedTeeth() {
                        liveOverlayTimerRef.current = null;
                        const nextResult = pendingLiveToothRefsRef.current.values().next();
                        if (nextResult.done || sceneRef.current !== scene) {
                          pendingLiveToothRefsRef.current.clear();
                          return;
                        }
                        const next = nextResult.value;
                        pendingLiveToothRefsRef.current.delete(next);
                        liveOverlayUpdatedAtRef.current = performance.now();
                        syncLiveOverlaysRef.current(scene, [next]);
                        if (pendingLiveToothRefsRef.current.size > 0) {
                          liveOverlayTimerRef.current = window.setTimeout(
                            flushPendingMovedTeeth,
                            LIVE_GEOMETRY_UPDATE_INTERVAL_MS,
                          );
                        }
                      };
                      const delay = Math.max(0, LIVE_GEOMETRY_UPDATE_INTERVAL_MS - elapsed);
                      // Let the pose render before updating revision-bound review items.
                      liveOverlayTimerRef.current = window.setTimeout(
                        flushPendingMovedTeeth,
                        Math.max(16, delay),
                      );
                    } else {
                      if (liveOverlayTimerRef.current !== null) {
                        window.clearTimeout(liveOverlayTimerRef.current);
                        liveOverlayTimerRef.current = null;
                      }
                      pendingLiveToothRefsRef.current.clear();
                    }
                  });
                } else {
                  sceneRef.current = null;
                  setSceneReady(false);
                  setLiveFindingCounts(null);
                  setFindingReviewItems([]);
                  liveGeometryFindingsRef.current = [];
                  setReviewingFinding(null);
                }
                viewport?.onSceneReady?.(scene);
                if (scene) {
                  syncLiveOverlaysRef.current(scene, null);
                  refreshCommittedLiveFindings(scene);
                }
              }}
            />
            {planArches.length > 1 ? (
              <div className="cad-seg-arch-toggle" data-testid="screen3-arch-toggle">
                <ArchVisibilitySelector value={arch} onChange={chooseArch} />
              </div>
            ) : null}
            {!editable ? (
              <div
                className="s3-readonly"
                role="status"
                data-testid="screen3-readonly-banner"
                data-status={session.status ?? ""}
                data-reasons={(session.status_reasons ?? []).join(",")}
              >
                <span>
                  {session.status === "STALE_SOURCE"
                    ? "The accepted teeth changed in Verify Teeth after this plan was made. This plan is read-only."
                    : "This plan is read-only."}
                </span>
                {session.status === "STALE_SOURCE" && onReplace ? (
                  confirmReplace ? (
                    <span className="s3-readonly-actions">
                      Archive this plan and start again from the accepted teeth?
                      <button
                        type="button"
                        className="primary-button"
                        data-testid="screen3-replace-confirm"
                        disabled={mutating === "create_session"}
                        onClick={onReplace}
                      >
                        Start new plan
                      </button>
                      <button
                        type="button"
                        className="text-button"
                        onClick={() => setConfirmReplace(false)}
                      >
                        Cancel
                      </button>
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="text-button"
                      data-testid="screen3-replace"
                      onClick={() => setConfirmReplace(true)}
                    >
                      Start a new plan from the accepted teeth…
                    </button>
                  )
                ) : null}
              </div>
            ) : null}
            {selectionCount > 0 && openTool !== "staging" ? (
              <aside
                className="s3-inspector-float"
                aria-label="Inspector"
                data-testid="screen3-inspector"
              >
                <NumericInspector
                  planning={planning}
                  displayLabel={selectedOne ? labels.get(selectedOne) : undefined}
                  movementStepMm={movementStepMm}
                  onMovementStepMmChange={setMovementStepMm}
                  crown={
                    selection.length === 1
                      ? (loadedGeometry?.crowns.get(selection[0]) ?? null)
                      : null
                  }
                />
              </aside>
            ) : null}
            {activityLoader}
            {!teethLoading && contextLoading && !contextFailed ? (
              <div
                className="s3-base-preview-note"
                role="status"
                data-testid="screen3-context-loading"
              >
                Loading the prepared gingiva and base before treatment planning.
              </div>
            ) : null}
            {contextFailed ? (
              <div
                className="s3-state-card s3-viewport-card"
                role="alert"
                data-testid="screen3-context-error"
              >
                <strong className="s3-state-title">The gingiva context could not be loaded.</strong>
                <p>Retry loading the presentation context from Verify Teeth.</p>
                <div className="s3-actions">
                  <button
                    type="button"
                    className="secondary-button"
                    data-testid="screen3-context-retry"
                    onClick={onRetryContext}
                  >
                    Try again
                  </button>
                </div>
              </div>
            ) : null}
            {visibleBaseArches.length > 0 ? (
              <div
                className="s3-base-preview-note"
                role="status"
                data-testid="screen3-presentation-base-note"
              >
                Closed base preview · presentation only · review required
              </div>
            ) : null}
            {invalidBaseArches.length > 0 ? (
              <div
                className="s3-base-preview-error"
                role="alert"
                data-testid="screen3-presentation-base-error"
              >
                The closed base preview could not be displayed. The accepted scan remains unchanged.
              </div>
            ) : null}
            {!contextFailed && contextUnavailable ? (
              <div
                className="s3-state-card s3-viewport-card"
                role="alert"
                data-testid="screen3-context-unavailable"
              >
                <strong className="s3-state-title">The scan-base context could not be loaded.</strong>
                <p>
                  The uploaded scan is preserved; only its Screen 3 presentation is unavailable.
                </p>
                <div className="s3-actions">
                  <button
                    type="button"
                    className="secondary-button"
                    data-testid="screen3-context-retry"
                    onClick={onRetryContext}
                  >
                    Retry scan-base context
                  </button>
                </div>
              </div>
            ) : null}
            {geometry.state === "error" ? (
              <div
                className="s3-state-card s3-viewport-card"
                role="alert"
                data-testid="screen3-geometry-error"
                data-message={geometry.message}
              >
                <strong className="s3-state-title">The teeth could not be loaded.</strong>
                <div className="s3-actions">
                  <button type="button" className="secondary-button" onClick={onRetryGeometry}>
                    Try again
                  </button>
                </div>
              </div>
            ) : null}
            <span
              hidden
              data-testid="screen3-geometry"
              data-state={geometry.state}
              data-crowns={loadedGeometry ? String(loadedGeometry.crowns.size) : ""}
              data-blob-sha256={loadedGeometry?.blobSha256 ?? ""}
              data-context={planArches
                .map((item) => {
                  const state = context.byArch[item];
                  return `${item}:${
                    state?.state === "ready"
                      ? state.geometry
                        ? "ready"
                        : "none"
                      : (state?.state ?? "loading")
                  }`;
                })
                .join(",")}
            />
          </div>
        }
        transport={
          <Screen3Timeline
            planning={planning}
            findingStages={new Map()}
            focus={openTool === "staging" || openTool === "movement" ? openTool : null}
            ghosts={ghosts}
            onGhosts={setGhosts}
            advanced={advanced}
            onAdvanced={setAdvanced}
            onEditTooth={(toothRef) => {
              planning.select(toothRef, "replace");
              planning.setStageIndex(
                planning.getState().staging?.stage_count
                  ? planning.getState().staging!.stage_count - 1
                  : 0,
              );
              setOpenTool("movement");
              setAdvanced(false);
            }}
          />
        }
      />
      <ProfessionalSettingsModal
        open={settingsOpen}
        onOpenChange={onSettingsOpenChange ?? (() => undefined)}
        treatmentPlan={buildTreatmentPlanSettings({
          planning,
          plan,
          staging,
          editable,
          mutating: mutating !== null,
          onOpenAdvancedStaging: () => {
            setOpenTool("staging");
            setAdvanced(true);
            onSettingsOpenChange?.(false);
          },
        })}
      />
    </div>
  );
}

function buildTreatmentPlanSettings({
  planning,
  plan,
  staging,
  editable,
  mutating,
  onOpenAdvancedStaging,
}: {
  planning: PlanningStore;
  plan: PlanDocument | null;
  staging: StagingDocument | null;
  editable: boolean;
  mutating: boolean;
  onOpenAdvancedStaging: () => void;
}): TreatmentPlanSettings | undefined {
  if (!plan || !staging) return undefined;
  return {
    convention: plan.convention_config,
    stageCount: staging.stage_count,
    timingMode: String(staging.timing.mode ?? "SYNCHRONOUS"),
    scheduledToothCount: plan.teeth.filter((tooth) => tooth.timing_window !== null).length,
    canEdit: editable,
    mutating,
    onSaveLimits: (limits) => planning.stagingLimitsEdit(limits),
    onResetSchedule: () =>
      planning.timingWindowsEdit(
        plan.teeth
          .filter((tooth) => tooth.timing_window !== null)
          .map((tooth) => ({ tooth_ref: tooth.tooth_ref, timing_window: null })),
      ),
    onOpenAdvancedStaging,
  };
}
