/**
 * Isolated Screen 3 presentation of the imported Keep-All case.
 *
 * Crowns are read through the production reader on the server. The session, poses
 * and stages exist only in memory. Leaving or reloading does not accept the case.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArchVisibilitySelector,
  type ArchVisibility,
} from "../../workspace/ArchVisibilitySelector";
import { CadShell } from "../../workspace/CadShell";
import { CadTopBar } from "../../workspace/CadTopBar";
import { DEFAULT_API_BASE_URL, type ArchContextGeometry } from "../api";
import { toothLabels, toothNumber } from "../clinicalText";
import { GeometryCache, type SessionGeometry } from "../geometryCache";
import { HistoryControls } from "../HistoryControls";
import { NumericInspector } from "../NumericInspector";
import { createPlanningStore, usePlanningState, type PlanningStore } from "../planningStore";
import type { PoseScene, ViewPreset } from "../scene/PoseScene";
import type { GizmoMode } from "../scene/ToothFrameGizmo";
import { Screen3Timeline } from "../Screen3Timeline";
import { Screen3Viewport, type ViewRequest } from "../Screen3Viewport";
import { ToolsPanel, type ToolId } from "../ToolsPanel";
import type { Arch } from "../types";
import { stagingProgress } from "../stagingProgress";
import { DEMO_WORKSPACE_CASE_ID } from "./demoEntry";
import { OriginalScanDemo, type OriginalScanDocument } from "./OriginalScanDemo";
import { DemoAttachmentPanel, DemoIprPanel, DemoReview } from "./demoPanels";
import { createDemoScreen3Api, type DemoWorkspaceDocument } from "./demoSession";
import {
  syncDemoOverlays,
  type AttachmentShape,
  type DemoAttachment,
  type DemoIprMark,
} from "./demoOverlays";

const DEMO_FIT = 0.8;

export interface DemoWorkspaceProps {
  caseId?: string;
  onExit?: () => void;
}

export function DemoWorkspace({
  caseId = DEMO_WORKSPACE_CASE_ID,
  onExit,
}: DemoWorkspaceProps): JSX.Element {
  const [planning, setPlanning] = useState<PlanningStore | null>(null);
  const [geometry, setGeometry] = useState<SessionGeometry | null>(null);
  const [context, setContext] = useState<Partial<Record<Arch, ArchContextGeometry | null>>>({});
  const [error, setError] = useState<string | null>(null);
  const [originalScan, setOriginalScan] = useState<OriginalScanDocument | null>(null);
  const [phase, setPhase] = useState("Loading the original case scans");
  const [contacts, setContacts] = useState<{ a: string; b: string; separation_mm: number }[]>([]);

  useEffect(() => {
    const base = DEFAULT_API_BASE_URL.replace(/\/+$/, "");
    const cache = new GeometryCache({ persistent: null });
    let cancelled = false;
    void (async () => {
      try {
        setPhase("Loading the original case scans");
        const response = await fetch(`${base}/cases/${caseId}/demo-workspace`);
        if (!response.ok) {
          const body = await response.json().catch(() => null);
          throw new Error(body?.detail?.code ?? "demo_unavailable");
        }
        const document = (await response.json()) as DemoWorkspaceDocument;
        if (document.presentation === "original_scan") {
          if (
            document.case_id !== caseId ||
            document.teeth.length !== 0 ||
            document.fdi_authoritative !== false ||
            document.clinical_acceptance !== false ||
            document.writes !== false ||
            !document.source_scan_sha256?.upper ||
            !document.source_scan_sha256?.lower
          ) {
            throw new Error("demo_document_invalid");
          }
          if (!cancelled) {
            setOriginalScan({
              case_id: document.case_id,
              presentation: "original_scan",
              clinical_acceptance: false,
              fdi_authoritative: false,
              writes: false,
              segmentation_available: false,
              segmentation_status: document.segmentation_status,
              doctor_message:
                document.doctor_message ??
                "Teeth have not been separated. This view is the original scan.",
              source_kind: document.source_kind,
              source_scan_sha256: document.source_scan_sha256 ?? { upper: "", lower: "" },
              face_count: document.face_count ?? { upper: null, lower: null },
              teeth: [],
            });
          }
          return;
        }
        if (
          document.case_id !== caseId ||
          document.clinical_acceptance !== false ||
          document.treatment_session_created !== false ||
          document.fdi_authoritative !== false ||
          document.writes !== false
        ) {
          throw new Error("demo_document_invalid");
        }
        setContacts(document.contacts ?? []);
        setPhase("Checking crown geometry");
        const blobResponse = await fetch(
          `${base}/cases/${caseId}/demo-workspace/geometry?blob_sha256=${document.blob_sha256}`,
        );
        if (!blobResponse.ok) throw new Error("demo_geometry_unavailable");
        const blob = await blobResponse.arrayBuffer();
        if (cancelled) return;
        const api = createDemoScreen3Api(document, {
          blob,
          context: async (arch) => {
            const contextResponse = await fetch(
              `${base}/cases/${caseId}/demo-workspace/context/${arch}`,
            );
            if (contextResponse.status === 404) return null;
            if (!contextResponse.ok) return null;
            const baseFaceStart = Number(
              contextResponse.headers.get("X-Demo-Base-Face-Start") ?? "0",
            );
            return {
              buffer: await contextResponse.arrayBuffer(),
              baseFaceStart: Number.isFinite(baseFaceStart) ? baseFaceStart : 0,
              shellStatus: contextResponse.headers.get("X-Demo-Shell-Status") ?? undefined,
              shellSource: contextResponse.headers.get("X-Demo-Shell-Source") ?? undefined,
            };
          },
        });
        setPhase("Preparing the view");
        const store = createPlanningStore(api);
        await store.open();
        const loaded = await cache.loadSession(api);
        if (cancelled) return;
        setPlanning(store);
        setGeometry(loaded);
        performance.mark("demo-teeth-ready");
        setPhase("Adding the gingiva");
        const arches = ["upper", "lower"] as const;
        const next: Partial<Record<Arch, ArchContextGeometry | null>> = {};
        await Promise.all(
          arches.map(async (arch) => {
            const buffer = await api.getArchContext(arch);
            next[arch] = buffer;
          }),
        );
        if (!cancelled) {
          setContext(next);
          performance.mark("demo-gingiva-ready");
        }
      } catch (cause) {
        if (!cancelled) {
          const code = cause instanceof Error ? cause.message : "demo_unavailable";
          setError(
            code === "source_scan_hash_mismatch" || code === "source_scan_changed"
              ? "The verified source hash does not match this case. No mesh was loaded."
              : code === "source_scan_unavailable"
                ? "The original source scans are unavailable. No demo or substitute geometry was loaded."
                : "This case's original scan workspace could not be opened.",
          );
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [caseId]);

  if (originalScan) {
    return <OriginalScanDemo document={originalScan} onExit={onExit} />;
  }
  if (error) {
    return (
      <section className="s3-root" data-testid="demo-workspace" data-demo-workspace="true">
        <p role="alert">{error}</p>
      </section>
    );
  }
  if (!planning || !geometry) {
    return (
      <section className="s3-root" data-testid="demo-workspace" data-demo-workspace="loading">
        <p role="status">{phase}</p>
      </section>
    );
  }
  return (
    <ReadyDemo
      planning={planning}
      geometry={geometry}
      context={context}
      gingivaReady={Object.keys(context).length > 0}
      contacts={contacts}
      onExit={onExit}
    />
  );
}

function ReadyDemo({
  planning,
  geometry,
  context,
  gingivaReady,
  contacts,
  onExit,
}: {
  planning: PlanningStore;
  geometry: SessionGeometry;
  context: Partial<Record<Arch, ArchContextGeometry | null>>;
  gingivaReady: boolean;
  contacts: readonly { a: string; b: string; separation_mm: number }[];
  onExit?: () => void;
}): JSX.Element {
  const plan = usePlanningState(planning, (state) => state.plan);
  const selection = usePlanningState(planning, (state) => state.selection);
  const staging = usePlanningState(planning, (state) => state.staging);
  const stageIndex = usePlanningState(planning, (state) => state.stageIndex);
  const [tool, setTool] = useState<ToolId | null>(null);
  const [handle, setHandle] = useState<GizmoMode>("translate");
  const [ghosts, setGhosts] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [arch, setArch] = useState<ArchVisibility>("both");
  const [viewRequest, setViewRequest] = useState<ViewRequest | null>(null);
  const [ipr, setIpr] = useState<DemoIprMark[]>([]);
  const [attachments, setAttachments] = useState<DemoAttachment[]>([]);
  const [shape, setShape] = useState<AttachmentShape>("rectangular");
  const sceneRef = useRef<PoseScene | null>(null);
  const [sceneEpoch, setSceneEpoch] = useState(0);
  const labels = useMemo(() => toothLabels(plan?.teeth), [plan]);
  const labelFor = (ref: string) => {
    const tooth = plan?.teeth.find((item) => item.tooth_ref === ref);
    return tooth ? toothNumber(tooth) : ref;
  };
  const movingTeeth = staging ? stagingProgress(staging).plannedTeeth : 0;
  const upperCount = plan?.teeth.filter((tooth) => tooth.arch === "upper").length ?? 0;
  const lowerCount = plan?.teeth.filter((tooth) => tooth.arch === "lower").length ?? 0;
  const selectedPair = selection.length === 2 ? selection : null;
  const contactKey = (pair: readonly string[]) => [...pair].sort().join("|");
  const measuredKeys = new Set(contacts.map((item) => contactKey([item.a, item.b])));
  const pairIsContact = selectedPair !== null && measuredKeys.has(contactKey(selectedPair));
  const selectedOne = selection.length === 1 ? selection[0] : null;
  const archVisible = useMemo<Record<Arch, boolean>>(
    () => ({ upper: arch !== "lower", lower: arch !== "upper" }),
    [arch],
  );
  const showView = (preset: ViewPreset) => {
    setViewRequest((current) => ({ preset, nonce: (current?.nonce ?? 0) + 1 }));
  };
  const chooseArch = (next: ArchVisibility) => {
    setArch(next);
    showView(next === "both" ? "front" : next);
  };
  const changeTool = (next: ToolId | null) => {
    setTool(next);
    const count = planning.getState().staging?.stage_count ?? 0;
    if (next === "movement" && count > 1) planning.setStageIndex(count - 1);
  };
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let frames = 0;
    let stop = false;
    const tick = () => {
      if (stop || !sceneRef.current) return;
      syncDemoOverlays(sceneRef.current, ipr, attachments);
      frames += 1;
      if (frames < 12 && sceneRef.current.toothRefs.length === 0) requestAnimationFrame(tick);
    };
    tick();
    return () => {
      stop = true;
    };
  }, [ipr, attachments, sceneEpoch, stageIndex, plan?.version_id]);
  const markContact = () => {
    if (!selectedPair) return;
    const [a, b] = selectedPair;
    const key = [a, b].sort().join("|");
    setIpr((current) =>
      current.some((mark) => [mark.a, mark.b].sort().join("|") === key)
        ? current
        : [
            ...current,
            {
              id: key,
              a,
              b,
              label: `${labelFor(a)} – ${labelFor(b)}`,
              amountMm: 0.3,
            },
          ],
    );
  };
  const placeAttachment = () => {
    if (!selectedOne) return;
    const id = `${selectedOne}:${attachments.length + 1}`;
    setAttachments((current) => [
      ...current,
      {
        id,
        toothRef: selectedOne,
        label: labelFor(selectedOne),
        shape,
        offset: [0, 0, 0.15],
        turnDeg: 0,
      },
    ]);
  };

  return (
    <section
      className="s3-root is-demo-workspace"
      data-testid="demo-workspace"
      data-demo-workspace="true"
      data-clinical-acceptance="false"
      data-case-id={planning.getState().caseId}
      aria-label="Demo workspace"
    >
      <CadShell
        experienceMode="doctor"
        className="is-treatment-workspace is-viewport-first is-extreme-simple is-demo-workspace"
        header={
          <CadTopBar
            eyebrow="DEMO WORKSPACE"
            caseName="Imported segmentation"
            testId="demo-topbar"
            status={
              <span className="s3-demo-banner is-inline" data-testid="demo-banner">
                <strong>DEMO</strong>
                <span>Not clinically validated</span>
              </span>
            }
            undoRedo={<HistoryControls planning={planning} compact />}
            onRequestNewCase={onExit}
          />
        }
        toolRail={
          <ToolsPanel
            planning={planning}
            gizmoMode={handle}
            onGizmoMode={setHandle}
            ghosts={ghosts}
            onGhosts={setGhosts}
            advanced={advanced}
            onAdvanced={setAdvanced}
            tints={new Map()}
            validationStatus={{ label: "Not checked", tone: "idle" }}
            open={tool}
            onOpenChange={changeTool}
            simulatedPreview
            ipr={
              <DemoIprPanel
                pairLabel={
                  selectedPair
                    ? `${labelFor(selectedPair[0])} – ${labelFor(selectedPair[1])}`
                    : null
                }
                canMark={pairIsContact}
                blockedReason={selectedPair && !pairIsContact ? "Not a measured contact" : null}
                marks={ipr}
                onMark={markContact}
                onAmount={(id, amountMm) =>
                  setIpr((current) =>
                    current.map((mark) => (mark.id === id ? { ...mark, amountMm } : mark)),
                  )
                }
                onRemove={(id) => setIpr((current) => current.filter((mark) => mark.id !== id))}
              />
            }
            attachments={
              <DemoAttachmentPanel
                toothLabel={selectedOne ? labelFor(selectedOne) : null}
                canPlace={selectedOne !== null}
                shape={shape}
                onShape={setShape}
                onPlace={placeAttachment}
                attachments={attachments}
                onNudge={(id, axis, delta) =>
                  setAttachments((current) =>
                    current.map((item) => {
                      if (item.id !== id) return item;
                      const offset: [number, number, number] = [...item.offset];
                      offset[axis] += delta;
                      return { ...item, offset };
                    }),
                  )
                }
                onTurn={(id, delta) =>
                  setAttachments((current) =>
                    current.map((item) =>
                      item.id === id ? { ...item, turnDeg: (item.turnDeg + delta) % 360 } : item,
                    ),
                  )
                }
                onRemove={(id) =>
                  setAttachments((current) => current.filter((item) => item.id !== id))
                }
              />
            }
            review={
              <DemoReview
                upperCount={upperCount}
                lowerCount={lowerCount}
                movingTeeth={movingTeeth}
                stageIndex={stageIndex}
                stageCount={staging?.stage_count ?? 0}
                shells={{
                  upper: context.upper?.shellStatus,
                  lower: context.lower?.shellStatus,
                  upperSource: context.upper?.shellSource,
                  lowerSource: context.lower?.shellSource,
                }}
                ipr={ipr}
                attachments={attachments}
              />
            }
            validation={
              <p className="cad-tool-status">
                No clinical check is run here. The imported segmentation remains unaccepted.
              </p>
            }
            history={<HistoryControls planning={planning} keyboard={false} undoRedo={false} />}
          />
        }
        viewport={
          <div className="s3-stage">
            <Screen3Viewport
              planning={planning}
              geometry={geometry}
              ghostsVisible={ghosts}
              gizmoMode={tool === "movement" ? handle : null}
              context={context}
              archVisible={archVisible}
              viewRequest={viewRequest}
              labels={labels}
              fitFill={DEMO_FIT}
              gingivaPresentation="standard"
              fitVisibleOnly
              contactShadow
              calmFinish
              gizmoSize={0.58}
              stageGlideMs={220}
              deferBvh
              onSceneReady={(scene) => {
                sceneRef.current = scene;
                setSceneEpoch((value) => value + 1);
              }}
            />
            <div className="cad-seg-arch-toggle" data-testid="demo-arch-toggle">
              <ArchVisibilitySelector value={arch} onChange={chooseArch} />
            </div>
            {gingivaReady ? null : (
              <p className="s3-demo-phase" role="status">
                Adding the gingiva…
              </p>
            )}
            {tool === "ipr" || tool === "attachments" ? (
              <p className="s3-demo-simulated" data-testid="demo-simulated-caption">
                SIMULATED PREVIEW — NOT A CLINICAL PRESCRIPTION
              </p>
            ) : null}
            {selection.length > 0 && tool !== "staging" && inspectorOpen ? (
              <aside
                className="s3-inspector-float"
                aria-label="Inspector"
                data-testid="demo-inspector"
              >
                <button
                  type="button"
                  className="s3-demo-inspector-hide"
                  onClick={() => setInspectorOpen(false)}
                >
                  Hide
                </button>
                <NumericInspector planning={planning} />
              </aside>
            ) : selection.length > 0 && tool !== "staging" ? (
              <button
                type="button"
                className="s3-demo-inspector-show"
                data-testid="demo-inspector-show"
                onClick={() => setInspectorOpen(true)}
              >
                Details
              </button>
            ) : null}
          </div>
        }
        transport={
          <Screen3Timeline
            planning={planning}
            findingStages={new Map()}
            focus={tool === "staging" || tool === "movement" ? tool : null}
            ghosts={ghosts}
            onGhosts={setGhosts}
            advanced={advanced}
            onAdvanced={setAdvanced}
          />
        }
      />
    </section>
  );
}
