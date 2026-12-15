import { useEffect, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import type { SceneLayerRegistry } from "@alignerstudio/types";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import type { ViewportGizmo } from "three-viewport-gizmo";
import { createDoctorViewCube } from "./doctorViewCube";
import {
  resolveGingivaPresentationProfile,
  resolvePreparedBaseShading,
} from "./gingivaShading";
import type {
  GingivaDesignMode,
  GingivaDesignProposalPayload,
  ScanBaseDesignProposalPayload,
} from "../workspace/gingivaDesign";
import { applyPreparedEdgeTransition } from "./preparedEdgeTransition";
import { parseImportedScan } from "./scanGeometry";
import { installViewCubeRouting } from "./viewCubeRouting";
import type { DoctorViewId } from "../workspace/DoctorViewPad";
import { DOCTOR_VIEW_CUBE_LABELS, viewCubeTargetForDirection } from "../workspace/doctorViewCamera";
import type { ReviewIPRSite, ReviewStage, ReviewToothMesh } from "../review/types";
import type { MovementSummary } from "../review/types";
import type { DentalSceneGraph } from "./sceneGraph";
import {
  applyEnamelLayers,
  createEnamelMaterial,
  dentalMaterialProfiles,
  enamelProfileFor,
  enamelProfileForArch,
  profileColor,
  scanPrimaryProfile,
  type ToothPresentation,
} from "./materialProfiles";
import {
  buildLabeledSourceColors,
  buildPresentationBoundaryField,
  facesForPresentationMask,
  extractObservedGingivaSurface,
  resolveLabeledColorLabels,
  resolveLabeledPresentationMode,
  resolveLabeledRenderVertices,
  smoothGingivaPresentationBuffer,
  type LabeledSourceArch,
} from "./labeledSourceSurface";
import {
  computeDentalDisplayFrame,
  computeDentalDisplayFrameFromLabeled,
} from "./dentalDisplayFrame";
import {
  buildCervicalBoundaryGroup,
  buildReviewBoundaryGroup,
  refreshCervicalBoundaryResolution,
  type ReviewBoundaryLoop,
} from "./cervicalBoundaryPresentation";
import {
  findMatchingTooth,
  remainingMovementEndpoints,
  toothDisplayCentroid,
} from "./movementPresentation";
import { resolveGingivaPresentation } from "./syntheticGingiva";
import {
  preparedBaseFrameCompatible,
  reconstructionGingivaArches,
  verifyGingivaSourceAllowed,
  type AxisBounds,
} from "../workspace/verifyPresentationComposition";
import { reviewToothKey, toothMatchesKey } from "./toothKey";
import { float32PositionsFromVertices, uint32IndicesFromFaces } from "./geometryBuffers";
import type { CameraCommand } from "../interaction/model";
import {
  buildFv04PresentationGroup,
  pickFv04Instance,
  type Fv04ViewerInstance,
} from "./fv04CadScene";
import { gizmoAttachAllowed } from "./fv04CadTransform";
import {
  boxSelect,
  lassoSelect,
  regionReadout,
  sectionReadout,
  sectionView,
  type NdcPoint,
  type SelectableCentroid,
} from "./fv04SelectionSection";
import { buildFv04DerivedGroup, pickFv04DerivedInstance } from "./fv04DerivedGeometry";
import {
  geometricReadout,
  measureControlsMountedInDoctorViewport,
  measurePoints,
  measurementReadout,
  visualizeGeometricPairs,
  type GeometricPairFinding,
  type MeasurePoint,
  type VisualMesh,
} from "./fv04GeometricInteraction";
import { iprContactMarks, iprReadout } from "./fv06Contact";
import {
  attachmentMeshUserData,
  attachmentReadout,
  emptyAttachmentEditor,
  type AttachmentEditorState,
  type SurfaceAnchor,
} from "./fv07Attachment";
import { doctorPresentationToothLabel, toothReviewLabel } from "../interaction/model";
import { resolveLabelVisibility, type ToothLabelMode } from "./presentation/labelPolicy";
import { crownScreenBounds, surfaceLabelAnchor, visibleInScene } from "./surfaceLabelAnchor";
import { DENTAL_CAMERA_DIRECTIONS, installDentalStudioLighting } from "./presentation/lighting";
import {
  CAMERA_PRESETS,
  type CameraPresetId,
  type FitRequest,
  PRESENTATION_FIT_FILL,
  PRESENTATION_FIT_REVISION,
  createCaseSceneHierarchy,
  enableBvhAcceleration,
  isRenderedVisible,
  prepareMeshForPicking,
  pickToothFromPointer,
  resolveFitBounds,
  cameraPositionForBounds,
  computeObjectBounds,
  nearFarForSphere,
  disposeObjectTree,
  toothVisualStyle,
  setArchGroupVisibility,
  framingViewportMetrics,
} from "./workspace";

interface StageViewerProps {
  stage?: ReviewStage | null;
  sceneGraph: DentalSceneGraph;
  /** Final/target stage for ghost overlay and remaining-movement vectors. */
  targetStage?: ReviewStage | null;
  selectedTooth: string | null;
  /** Multi-selection foundation — additional semantic keys. */
  multiSelectedTeeth?: readonly string[];
  showUpper: boolean;
  showLower: boolean;
  /** Semantic arch isolation — null means use showUpper/showLower. */
  isolatedArch?: "upper" | "lower" | null;
  /** Isolate a single tooth by semantic key. */
  isolatedToothKey?: string | null;
  showOriginal: boolean;
  /** Opaque imported scan. Not a segmentation result. */
  scanPrimary?: boolean;
  /**
   * Review scene where these arches have no result yet: they keep their opaque imported scan (as
   * with `scanPrimary`) and the other arches draw no imported scan. Ignored when `scanPrimary`.
   */
  scanPrimaryArches?: readonly ("upper" | "lower")[] | null;
  /**
   * Stable key for camera-pose survival across mesh rebuilds (prep/brush).
   * Change it when the case or source uploads change so framing resets.
   */
  cameraFrameKey?: string;
  originalOpacity: number;
  wireframe: boolean;
  selectionHighlight?: boolean;
  hiddenToothIds: ReadonlySet<number>;
  onSelectTooth: (toothRef: string, options?: { additive?: boolean }) => void;
  onRegionSelect?: (toothKeys: readonly string[]) => void;
  onClearSelection?: () => void;
  onHoverTooth?: (toothRef: string | null) => void;
  hoveredToothKey?: string | null;
  cameraCommand?: { nonce: number; command: CameraCommand } | null;
  /** Label density. Applied in the render loop; it does not rebuild the scene. */
  labelMode?: ToothLabelMode;
  showBuiltinCameraTools?: boolean;
  /** True CAD faceted view cube (three-viewport-gizmo). */
  showViewCube?: boolean;
  showGrid?: boolean;
  showAxes?: boolean;
  orbitSensitivity?: "slow" | "standard" | "fast";
  renderQuality?: "balanced" | "high" | "performance";
  /** Keep the last frame visible while Screen 2 prepares planning geometry. */
  pauseRendering?: boolean;
  viewerBackground?: "navy" | "charcoal" | "slate" | "light";
  /**
   * "doctor": faces are labelled with the view they produce (−Y "Upper", +Y "Lower", patient
   * left/right) and Front / Upper / Lower / front-right corner clicks go to `onViewCubeSelect`
   * (canonical presets) instead of the cube's own rotation. Home reports "home".
   */
  viewCubeMode?: "native" | "doctor";
  onViewCubeSelect?: (view: DoctorViewId | "home") => void;
  /**
   * Edit Scans: per-arch source scan buffers for arches that show an automatic preparation.
   * Enables the presentation-only prepared edge transition on that arch's displayed scan.
   */
  preparedEdgeSources?: Partial<Record<"upper" | "lower", ArrayBuffer | null>> | null;
  /** Geometric pair / IPR debug marks — off in Doctor Mode (UX-2). */
  showTechnicalOverlays?: boolean;
  /** Doctor Mode presentation labels keyed by toothRef — never invent FDI. */
  presentationLabelsByKey?: ReadonlyMap<string, string>;
  /** Review state per toothRef for label styling (e.g. "verified", "review", "doctor", "missing"). */
  toothLabelStates?: ReadonlyMap<string, string>;
  /** Labels sit on the visible crown surface and hide when the crown point is occluded. */
  surfaceLabels?: boolean;
  onFit: () => void;
  onReset: () => void;
  gizmoMode?: "translate" | "rotate";
  onGizmoMovement?: (movement: MovementSummary) => void;
  /** When false, gizmo detaches — locked/excluded/unavailable teeth stay inspectable. */
  transformEnabled?: boolean;
  /** Selection-scoped controls rendered above the camera toolbar. */
  contextualToolbar?: ReactNode;
  /** UX-2R v5: original source mesh + per-vertex labels (not extracted teeth). */
  labeledSourceArches?: readonly LabeledSourceArch[] | null;
  /** Screen 2 presentation A/B; never affects reconstruction/export geometry. */
  gingivaSurfaceMode?: GingivaDesignMode;
  gingivaDesignProposals?: readonly GingivaDesignProposalPayload[] | null;
  scanBaseDesignProposals?: readonly ScanBaseDesignProposalPayload[] | null;
  /** PRESENTATION_ONLY cervical Line2 overlays (doctor adjust/verify). */
  showCervicalBoundaryCurves?: boolean;
  /** Doctor vs Technical — Technical may show rawer boundary debug styling. */
  experienceMode?: "doctor" | "technical";
  /** Sealed model instances. Presentation meshes are not clinical surfaces. */
  fv04Instances?: readonly Fv04ViewerInstance[];
  onFv04Pick?: (instanceId: string) => void;
  iprSites?: readonly ReviewIPRSite[];
  iprFreshness?: string | null;
  attachmentEditor?: AttachmentEditorState | null;
  onAttachmentPlace?: (anchor: SurfaceAnchor | null) => void;
  onAttachmentSelect?: (lineageId: string) => void;
  onAttachmentReposition?: (lineageId: string, anchor: SurfaceAnchor | null) => boolean;
  onAttachmentRotate?: (lineageId: string, yawRadians: number, tiltRadians: number) => boolean;
  /** Real mesh surface pick (local brush center / boundary edit). */
  onSurfacePick?: (hit: {
    point: [number, number, number];
    /** Same hit in the picked mesh's own frame (source scan coordinates, no display yaw). */
    sourcePoint: [number, number, number];
    normal: [number, number, number];
    arch: "upper" | "lower";
  }) => void;
  /** Adjust review polylines in source coordinates, coloured by review status. */
  reviewBoundaryLoops?: readonly ReviewBoundaryLoop[];
  surfacePickEnabled?: boolean;
  /** Verify Teeth — tighter professional framing + preset fill. */
  verifyPresentationMode?: boolean;
  /**
   * Segmentation / Adjust review materials: porcelain enamel and coral prepared base with
   * smoothed shading normals, without Verify's framing. Presentation only.
   */
  reviewPresentation?: boolean;
  /** Frame like Edit Scans (scan fill and presentation scale) so Screen 2 keeps one composition. */
  scanFraming?: boolean;
}

interface ToothRecord {
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial;
  label: HTMLDivElement;
  tooth: ReviewToothMesh;
  toothKey: string;
  colorTarget: THREE.Color;
  emissiveTarget: THREE.Color;
  emissiveIntensityTarget: number;
  opacityTarget: number;
}

const CAMERA_TRANSITION_MS = 420;

const NATIVE_VIEW_CUBE_LABELS = {
  top: "Upper",
  bottom: "Lower",
  front: "Front",
  back: "Back",
  left: "Left",
  right: "Right",
} as const;
const SELECTION_LERP = 0.18;

const PRESET_DIRECTIONS: Record<CameraPresetId, THREE.Vector3> = Object.fromEntries(
  CAMERA_PRESETS.map((preset) => [
    preset.id,
    new THREE.Vector3(...preset.direction),
  ]),
) as Record<CameraPresetId, THREE.Vector3>;

function archTeethBounds(
  teeth: readonly { arch: string; vertices: readonly (readonly [number, number, number])[] }[],
  arch: "upper" | "lower",
): AxisBounds | null {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const tooth of teeth) {
    if (tooth.arch !== arch) continue;
    for (const vertex of tooth.vertices) {
      for (let axis = 0; axis < 3; axis += 1) {
        const value = vertex[axis]!;
        if (value < min[axis]!) min[axis] = value;
        if (value > max[axis]!) max[axis] = value;
      }
    }
  }
  return Number.isFinite(min[0]) ? { min, max } : null;
}

function marqueeStyle(
  host: HTMLDivElement | null,
  drag: { x0: number; y0: number; x1: number; y1: number },
): { left: number; top: number; width: number; height: number } {
  const bounds = host?.getBoundingClientRect();
  const left = Math.min(drag.x0, drag.x1) - (bounds?.left ?? 0);
  const top = Math.min(drag.y0, drag.y1) - (bounds?.top ?? 0);
  return {
    left,
    top,
    width: Math.abs(drag.x1 - drag.x0),
    height: Math.abs(drag.y1 - drag.y0),
  };
}

function plannedSurfaceAnchor(
  mesh: THREE.Mesh,
  worldPoint: THREE.Vector3,
): SurfaceAnchor | null {
  const data = mesh.userData as {
    geometryClass?: string;
    presentationOnly?: boolean;
    instanceId?: number | string;
  };
  if (data.presentationOnly || data.geometryClass !== "PLANNED_MESH" || data.instanceId == null) {
    return null;
  }
  const geometry = mesh.geometry as THREE.BufferGeometry & {
    boundsTree?: {
      closestPointToPoint: (
        point: THREE.Vector3,
        target: { point?: THREE.Vector3; faceIndex?: number },
      ) => { point?: THREE.Vector3; faceIndex?: number } | null;
    };
  };
  const tree = geometry.boundsTree;
  const index = geometry.index;
  const positions = geometry.getAttribute("position");
  if (!tree || !index || !positions) return null;
  const target: { point?: THREE.Vector3; faceIndex?: number } = {};
  const hit = tree.closestPointToPoint(mesh.worldToLocal(worldPoint.clone()), target);
  if (!hit?.point || hit.faceIndex == null || !Number.isFinite(hit.faceIndex)) return null;
  const face = hit.faceIndex;
  const a = index.getX(face * 3);
  const b = index.getX(face * 3 + 1);
  const c = index.getX(face * 3 + 2);
  const va = new THREE.Vector3().fromBufferAttribute(positions, a);
  const vb = new THREE.Vector3().fromBufferAttribute(positions, b);
  const vc = new THREE.Vector3().fromBufferAttribute(positions, c);
  const normal = new THREE.Vector3().crossVectors(vb.clone().sub(va), vc.clone().sub(va));
  if (normal.lengthSq() <= 1e-12) return null;
  normal.transformDirection(mesh.matrixWorld).normalize();
  const point = mesh.localToWorld(hit.point.clone());
  if (worldPoint.clone().sub(point).dot(normal) < 0) normal.negate();
  if (![point.x, point.y, point.z, normal.x, normal.y, normal.z].every(Number.isFinite)) return null;
  return {
    toothInstanceId: String(data.instanceId),
    point: [point.x, point.y, point.z],
    normal: [normal.x, normal.y, normal.z],
    faceIndex: face,
  };
}

function clickSurfaceAnchor(hit: THREE.Intersection): SurfaceAnchor | null {
  const data = hit.object.userData as {
    geometryClass?: string;
    presentationOnly?: boolean;
    instanceId?: number | string;
  };
  if (data.presentationOnly || data.geometryClass !== "PLANNED_MESH" || data.instanceId == null) {
    return null;
  }
  if (!hit.face || hit.faceIndex == null) return null;
  const normal = hit.face.normal.clone().transformDirection(hit.object.matrixWorld);
  if (normal.lengthSq() <= 1e-12) return null;
  normal.normalize();
  return {
    toothInstanceId: String(data.instanceId),
    point: [hit.point.x, hit.point.y, hit.point.z],
    normal: [normal.x, normal.y, normal.z],
    faceIndex: hit.faceIndex,
  };
}

function twistAboutNormal(normal: readonly [number, number, number], quaternion: THREE.Quaternion): number {
  const axis = new THREE.Vector3(...normal).normalize();
  if (!Number.isFinite(axis.lengthSq()) || axis.lengthSq() <= 1e-12) return Number.NaN;
  const probe = new THREE.Vector3(1, 0, 0);
  if (Math.abs(axis.dot(probe)) > 0.9) probe.set(0, 1, 0);
  const base = probe.clone().cross(axis).normalize();
  const turned = base.clone().applyQuaternion(quaternion);
  const projected = turned.projectOnPlane(axis);
  if (projected.lengthSq() <= 1e-8) return Number.NaN;
  projected.normalize();
  return Math.atan2(axis.dot(base.clone().cross(projected)), base.dot(projected));
}

function lassoPoints(
  host: HTMLDivElement | null,
  points: readonly { x: number; y: number }[],
): string {
  const bounds = host?.getBoundingClientRect();
  return points
    .map((point) => `${point.x - (bounds?.left ?? 0)},${point.y - (bounds?.top ?? 0)}`)
    .join(" ");
}

export function StageViewer({
  stage = null,
  sceneGraph,
  targetStage = null,
  selectedTooth,
  multiSelectedTeeth = [],
  showUpper,
  showLower,
  isolatedArch = null,
  isolatedToothKey = null,
  showOriginal,
  scanPrimary = false,
  scanPrimaryArches = null,
  cameraFrameKey = "default",
  originalOpacity,
  wireframe,
  selectionHighlight = true,
  labeledSourceArches = null,
  gingivaSurfaceMode = "existing",
  gingivaDesignProposals = null,
  scanBaseDesignProposals = null,
  showCervicalBoundaryCurves = true,
  reviewBoundaryLoops,
  experienceMode = "doctor",
  hiddenToothIds,
  onSelectTooth,
  onRegionSelect,
  onClearSelection,
  onHoverTooth,
  hoveredToothKey = null,
  cameraCommand = null,
  labelMode = "selected",
  showBuiltinCameraTools = true,
  showViewCube = false,
  showGrid = false,
  showAxes = false,
  orbitSensitivity = "standard",
  renderQuality = "balanced",
  pauseRendering = false,
  viewerBackground = "navy",
  viewCubeMode = "native",
  onViewCubeSelect,
  preparedEdgeSources = null,
  showTechnicalOverlays = false,
  presentationLabelsByKey,
  toothLabelStates,
  surfaceLabels = false,
  onFit,
  onReset,
  gizmoMode = "translate",
  onGizmoMovement,
  transformEnabled = true,
  contextualToolbar,
  fv04Instances = [],
  onFv04Pick,
  iprSites = [],
  iprFreshness = null,
  attachmentEditor = null,
  onAttachmentPlace,
  onAttachmentSelect,
  onAttachmentReposition,
  onAttachmentRotate,
  onSurfacePick,
  surfacePickEnabled = false,
  verifyPresentationMode = false,
  reviewPresentation = false,
  scanFraming = false,
}: StageViewerProps): JSX.Element {
  const containerRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const fitRef = useRef<((request?: FitRequest) => void) | null>(null);
  const resetRef = useRef<(() => void) | null>(null);
  const viewRef = useRef<((view: CameraPresetId) => void) | null>(null);
  const recordsRef = useRef<ToothRecord[]>([]);
  const selectRef = useRef(onSelectTooth);
  const viewCubeSelectRef = useRef(onViewCubeSelect);
  viewCubeSelectRef.current = onViewCubeSelect;
  const preparedEdgeSourcesRef = useRef(preparedEdgeSources);
  preparedEdgeSourcesRef.current = preparedEdgeSources;
  const clearSelectRef = useRef(onClearSelection);
  const hoverRef = useRef(onHoverTooth);
  const gizmoRef = useRef<TransformControls | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const [sceneGeneration, setSceneGeneration] = useState(0);
  const fv04MeshesRef = useRef<THREE.Mesh[]>([]);
  const measureOnRef = useRef(false);
  const recordMeasureRef = useRef<(hit: MeasurePoint | null, reason?: string) => void>(() => {});
  const [measureOn, setMeasureOn] = useState(false);
  const [measureHits, setMeasureHits] = useState<MeasurePoint[]>([]);
  const [measureRefusal, setMeasureRefusal] = useState<string | null>(null);
  const [regionMode, setRegionMode] = useState<"off" | "box" | "lasso">("off");
  const [regionNote, setRegionNote] = useState("Box and lasso off · not a diagnosis");
  const [regionDrag, setRegionDrag] = useState<{
    mode: "box" | "lasso";
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    points: Array<{ x: number; y: number }>;
  } | null>(null);
  const [sectionOn, setSectionOn] = useState(false);
  const [sectionOffset, setSectionOffset] = useState(0);
  const regionModeRef = useRef(regionMode);
  const onRegionSelectRef = useRef(onRegionSelect);
  const regionStartRef = useRef<{
    x: number;
    y: number;
    points: Array<{ x: number; y: number }>;
  } | null>(null);
  const orbitRef = useRef<OrbitControls | null>(null);
  const sectionPlaneRef = useRef(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0));
  regionModeRef.current = regionMode;
  onRegionSelectRef.current = onRegionSelect;
  const onFv04PickRef = useRef(onFv04Pick);
  onFv04PickRef.current = onFv04Pick;
  measureOnRef.current = measureOn;
  recordMeasureRef.current = (hit, reason) => {
    if (!hit) {
      setMeasureHits([]);
      setMeasureRefusal(reason ?? "surface_geometry_absent");
      return;
    }
    setMeasureRefusal(null);
    setMeasureHits((current) => [...current, hit].slice(-3));
  };
  const gizmoCallbackRef = useRef(onGizmoMovement);
  const attachmentMeshesRef = useRef<THREE.Mesh[]>([]);
  const attachmentEditorRef = useRef(attachmentEditor);
  const attachmentPlaceRef = useRef(onAttachmentPlace);
  const attachmentSelectRef = useRef(onAttachmentSelect);
  const attachmentRepositionRef = useRef(onAttachmentReposition);
  const attachmentRotateRef = useRef(onAttachmentRotate);
  attachmentEditorRef.current = attachmentEditor;
  attachmentPlaceRef.current = onAttachmentPlace;
  attachmentSelectRef.current = onAttachmentSelect;
  attachmentRepositionRef.current = onAttachmentReposition;
  attachmentRotateRef.current = onAttachmentRotate;
  const surfacePickRef = useRef(onSurfacePick);
  const surfacePickEnabledRef = useRef(surfacePickEnabled);
  surfacePickRef.current = onSurfacePick;
  surfacePickEnabledRef.current = surfacePickEnabled;
  /** Survive scene rebuilds so tool toggles / mesh reloads never auto-zoom. */
  const cameraPoseRef = useRef<{
    position: THREE.Vector3;
    target: THREE.Vector3;
    near: number;
    far: number;
    framed: boolean;
    /** Viewport height used when framing — ignore frames taken while layout was collapsed. */
    frameHeight: number;
    frameWidth: number;
    /** Invalidates preserved poses across cases / framing-math revisions. */
    frameKey: string;
  } | null>(null);
  const archContentRef = useRef<{ upper: THREE.Object3D; lower: THREE.Object3D } | null>(null);
  const ghostHighlightRef = useRef<((key: string | null) => void) | null>(null);
  const selectedToothRef = useRef(selectedTooth);
  const selectionHighlightRef = useRef(selectionHighlight);
  const multiSelectedRef = useRef(multiSelectedTeeth);
  const hoveredKeyRef = useRef<string | null>(null);
  const labelModeRef = useRef<ToothLabelMode>(labelMode);
  labelModeRef.current = labelMode;
  const surfaceLabelsRef = useRef(surfaceLabels);
  surfaceLabelsRef.current = surfaceLabels;
  const pauseRenderingRef = useRef(pauseRendering);
  pauseRenderingRef.current = pauseRendering;
  const toothPresentationRef = useRef<ToothPresentation>("standard");
  const reviewMaterials = verifyPresentationMode || reviewPresentation;
  toothPresentationRef.current = reviewMaterials ? "verify" : "standard";
  /** Edit Scans and the steps that share its composition frame identically. */
  const framingScan = scanPrimary || scanFraming;
  const applyVisualsRef = useRef<(() => void) | null>(null);
  const applyVisibilityRef = useRef<(() => void) | null>(null);
  /** Visibility / wireframe filters — applied without tearing down BVH meshes (WP-12). */
  const visibilityRef = useRef({
    effectiveShowUpper: true,
    effectiveShowLower: true,
    wireframe: false,
    hiddenToothIds,
    isolatedToothKey: null as string | null,
  });
  selectRef.current = onSelectTooth;
  clearSelectRef.current = onClearSelection;
  hoverRef.current = onHoverTooth;
  gizmoCallbackRef.current = onGizmoMovement;
  selectedToothRef.current = selectedTooth;
  selectionHighlightRef.current = selectionHighlight;
  multiSelectedRef.current = multiSelectedTeeth;

  const effectiveShowUpper =
    isolatedArch === "upper" || (isolatedArch === null && showUpper);
  const effectiveShowLower =
    isolatedArch === "lower" || (isolatedArch === null && showLower);
  visibilityRef.current = {
    effectiveShowUpper,
    effectiveShowLower,
    wireframe,
    hiddenToothIds,
    isolatedToothKey: isolatedToothKey ?? null,
  };

  useEffect(() => {
    if (orbitRef.current) {
      orbitRef.current.rotateSpeed = orbitSensitivity === "slow" ? 0.55 : orbitSensitivity === "fast" ? 1.35 : 0.85;
    }
  }, [orbitSensitivity]);

  useEffect(() => {
    rendererRef.current?.setPixelRatio(
      Math.min(
        window.devicePixelRatio,
        renderQuality === "high" ? 2 : renderQuality === "performance" ? 1 : 1.5,
      ),
    );
  }, [renderQuality]);

  useEffect(() => {
    applyVisualsRef.current?.();
  }, [selectionHighlight]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    container.classList.toggle("is-settings-grid", showGrid);
    container.classList.toggle("is-settings-axes", showAxes);
    const background = {
      navy: 0x0d1522,
      charcoal: 0x17191d,
      slate: 0x24303d,
      light: 0xdfe4e8,
    }[viewerBackground];
    if (sceneRef.current) {
      sceneRef.current.background = new THREE.Color(background);
      if (sceneRef.current.fog) sceneRef.current.fog.color.set(background);
    }
  }, [showGrid, showAxes, viewerBackground]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    enableBvhAcceleration();

    const scene = new THREE.Scene();
    const background = {
      navy: 0x0d1522,
      charcoal: 0x17191d,
      slate: 0x24303d,
      light: 0xdfe4e8,
    }[viewerBackground];
    scene.background = new THREE.Color(background);
    sceneRef.current = scene;
    installDentalStudioLighting(scene);

    // Lower FOV ≈ dental CAD facial framing (less perspective stretch; model reads larger).
    const camera = new THREE.PerspectiveCamera(28, 1, 0.05, 2000);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    rendererRef.current = renderer;
    renderer.localClippingEnabled = true;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, renderQuality === "high" ? 2 : renderQuality === "performance" ? 1 : 1.5));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    // Restrained exposure keeps the porcelain clearcoat controlled under ACES.
    renderer.toneMappingExposure = scanPrimary ? 0.98 : 1.05;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.replaceChildren(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const environment = pmrem.fromScene(new RoomEnvironment(), 0.18).texture;
    scene.environment = environment;
    scene.environmentIntensity = 0.48;
    pmrem.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    orbitRef.current = controls;
    controls.enableDamping = true;
    controls.rotateSpeed = orbitSensitivity === "slow" ? 0.55 : orbitSensitivity === "fast" ? 1.35 : 0.85;
    controls.enablePan = true;
    controls.enableZoom = true;

    let viewCube: ViewportGizmo | null = null;
    let uninstallViewCubeRouting: (() => void) | null = null;
    const doctorCube = viewCubeMode === "doctor";
    const cubeLabels = doctorCube ? DOCTOR_VIEW_CUBE_LABELS : NATIVE_VIEW_CUBE_LABELS;
    if (showViewCube) {
      viewCube = createDoctorViewCube(camera, renderer, container, cubeLabels);
      viewCube.attachControls(controls);
      if (doctorCube) {
        uninstallViewCubeRouting = installViewCubeRouting(viewCube, (direction) => {
          const target = viewCubeTargetForDirection(direction);
          const select = viewCubeSelectRef.current;
          if (!target || !select) return false;
          select(target);
          return true;
        });
      }
      container.dataset.viewCubeMode = doctorCube ? "doctor" : "native";
    }

    const transformControls = new TransformControls(camera, renderer.domElement);
    transformControls.setMode(gizmoMode);
    transformControls.setSpace("world");
    transformControls.setSize(0.75);
    transformControls.userData = {
      coordinateSpace: "world",
      clinicalFrame: false,
      clinical: false,
    };
    scene.add(transformControls);
    gizmoRef.current = transformControls;
    const handleGizmoChange = () => {
      const object = transformControls.object;
      if (!object || object.userData.kind === "fv07-attachment" || !gizmoCallbackRef.current) return;
      gizmoCallbackRef.current({
        translationX: object.position.x,
        translationY: object.position.y,
        translationZ: object.position.z,
        rotation: (object.rotation.y * 180) / Math.PI,
        tip: 0,
        torque: 0,
        angulation: 0,
        intrusion: 0,
        extrusion: 0,
      });
    };
    transformControls.addEventListener("objectChange", handleGizmoChange);
    const handleDragging = (event: { value: unknown }) => {
      controls.enabled = event.value !== true;
      if (event.value !== false) return;
      const object = transformControls.object;
      if (!object || object.userData.kind !== "fv07-attachment") return;
      const lineageId = String(object.userData.lineageId ?? "");
      const record = attachmentEditorRef.current?.records.find((item) => item.lineageId === lineageId);
      const restPosition = object.userData.restPosition as THREE.Vector3 | undefined;
      const restQuaternion = object.userData.restQuaternion as THREE.Quaternion | undefined;
      const restore = () => {
        if (restPosition) object.position.copy(restPosition);
        if (restQuaternion) object.quaternion.copy(restQuaternion);
      };
      if (!record) {
        restore();
        return;
      }
      if (transformControls.mode === "rotate") {
        const twist = twistAboutNormal(record.surfaceNormal, object.quaternion);
        const accepted =
          Number.isFinite(twist) &&
          attachmentRotateRef.current?.(
            lineageId,
            record.shape.yawRadians + twist,
            record.shape.tiltRadians,
          ) === true;
        if (!accepted) restore();
        return;
      }
      const tooth = recordsRef.current.find(
        (item) => String(item.tooth.instanceId) === record.toothInstanceId,
      );
      const guess = object.position
        .clone()
        .sub(new THREE.Vector3(...record.surfaceNormal).multiplyScalar(record.shape.depth / 2));
      const anchor = tooth ? plannedSurfaceAnchor(tooth.mesh, guess) : null;
      const accepted = attachmentRepositionRef.current?.(lineageId, anchor) === true;
      if (!accepted) restore();
    };
    transformControls.addEventListener("dragging-changed", handleDragging);

    const hierarchy = createCaseSceneHierarchy();
    scene.add(hierarchy.allContent);
    archContentRef.current = { upper: hierarchy.upperTeeth, lower: hierarchy.lowerTeeth };
    // Always build both arches; visibility filters update without BVH rebuild (WP-12).
    setArchGroupVisibility(hierarchy, "upper", true);
    setArchGroupVisibility(hierarchy, "lower", true);

    const originalObjects = new THREE.Group();
    originalObjects.name = "OriginalScans";
    hierarchy.referenceLayer.add(originalObjects);

    const presentationObjects = new THREE.Group();
    presentationObjects.name = "PresentationDepth";
    scene.add(presentationObjects);

    const raycastMeshes: THREE.Mesh[] = [];
    /** Base meshes that can hide a tooth label (BVH built on first surface-label use). */
    const labelOccluderBases: THREE.Mesh[] = [];
    const labels: HTMLDivElement[] = [];
    const records: ToothRecord[] = [];
    recordsRef.current = records;
    const fitMeshIndex: Array<{ object: THREE.Object3D; toothKey: string; arch: "upper" | "lower" }> =
      [];
    const layers: SceneLayerRegistry = sceneGraph.layers;
    const stage = sceneGraph.segmentedStage;
    const targetTeeth = targetStage?.teeth ?? [];
    const useLabeledSource =
      Array.isArray(labeledSourceArches) &&
      labeledSourceArches.length > 0 &&
      layers.segmentation.visible;

    const toothPassesFilter = (tooth: ReviewToothMesh): boolean => {
      const filters = visibilityRef.current;
      const archVisible =
        tooth.arch === "upper" ? filters.effectiveShowUpper : filters.effectiveShowLower;
      if (!archVisible) return false;
      if (filters.hiddenToothIds.has(tooth.instanceId)) return false;
      if (filters.isolatedToothKey && reviewToothKey(tooth) !== filters.isolatedToothKey) {
        return false;
      }
      return true;
    };

    const scanFrameSamples: ArrayLike<number>[] = [];
    let importedScanMeshCount = 0;
    const edgeTransitionState: Record<"upper" | "lower", string> = { upper: "off", lower: "off" };
    const pendingScanArches = !scanPrimary && scanPrimaryArches?.length ? scanPrimaryArches : null;
    const preparedBaseGeometryByArch = new Map<
      "upper" | "lower",
      { buffer: ArrayBuffer; geometry: THREE.BufferGeometry }
    >();
    if (
      layers["gingiva-base"].visible &&
      sceneGraph.showPreparedPresentationBase &&
      !useLabeledSource
    ) {
      for (const arch of ["upper", "lower"] as const) {
        if (arch === "upper" && !layers["upper-teeth"].visible) continue;
        if (arch === "lower" && !layers["lower-teeth"].visible) continue;
        const buffer = sceneGraph.preparedPresentationScans?.[arch];
        const teethBounds = archTeethBounds(stage.teeth, arch);
        if (!buffer || !teethBounds) continue;
        const geometry = parseImportedScan(buffer);
        if (!geometry) continue;
        geometry.computeBoundingBox();
        const box = geometry.boundingBox;
        if (
          !box ||
          !preparedBaseFrameCompatible(teethBounds, {
            min: [box.min.x, box.min.y, box.min.z],
            max: [box.max.x, box.max.y, box.max.z],
          })
        ) {
          continue;
        }
        preparedBaseGeometryByArch.set(arch, { buffer, geometry });
      }
    }
    if (showOriginal && layers["original-scan"].visible) {
      for (const arch of ["upper", "lower"] as const) {
        const buffer = sceneGraph.originalScans[arch];
        if (!buffer) continue;
        if (pendingScanArches && !pendingScanArches.includes(arch)) continue;
        const archScanPrimary = scanPrimary || Boolean(pendingScanArches);
        // The prepared base is the rendered scan context for this arch. Do not draw the raw scan
        // over it: coincident gray source faces can obscure the coral presentation surface.
        if (preparedBaseGeometryByArch.has(arch)) {
          continue;
        }
        const sharedGeometry = parseImportedScan(buffer);
        if (!sharedGeometry) continue;
        // Clone per scene mount. The parse cache is shared across Strict-Mode
        // remounts; reusing BufferGeometry after renderer.dispose() leaves dead
        // WebGL buffer handles and draws nothing (empty black viewport).
        const geometry = sharedGeometry.clone();
        geometry.userData.sharedImportedScan = false;
        if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
        const edgeSource = scanPrimary ? preparedEdgeSourcesRef.current?.[arch] ?? null : null;
        const edgeSourceGeometry = edgeSource && edgeSource !== buffer ? parseImportedScan(edgeSource) : null;
        if (edgeSource && edgeSourceGeometry) {
          const transition = applyPreparedEdgeTransition(
            geometry,
            buffer,
            edgeSource,
            edgeSourceGeometry,
            (array) => new THREE.BufferAttribute(array, 3),
          );
          edgeTransitionState[arch] = transition ? `band:${transition.bandFaces}/${transition.faceCount}` : "unchanged";
        }
        importedScanMeshCount += 1;
        const profile =
          arch === "upper"
            ? dentalMaterialProfiles.originalScanUpper
            : dentalMaterialProfiles.originalScanLower;
        const material = new THREE.MeshStandardMaterial(
          archScanPrimary
            ? { ...scanPrimaryProfile(arch) }
            : {
                ...profile,
                opacity: reviewPresentation ? Math.min(originalOpacity, 0.22) : originalOpacity,
              },
        );
        const mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = !reviewPresentation;
        mesh.receiveShadow = !reviewPresentation;
        if (reviewPresentation) mesh.renderOrder = -3;
        mesh.frustumCulled = false;
        geometry.computeBoundingSphere();
        geometry.computeBoundingBox();
        mesh.userData.presentationOnly = true;
        mesh.userData.arch = arch;
        mesh.userData.role = "original-scan";
        mesh.userData.scanSource = "imported";
        mesh.userData.geometryClass = "IMPORTED_SCAN";
        if (scanPrimary || surfacePickEnabled) prepareMeshForPicking(mesh);
        originalObjects.add(mesh);
        // Edit Scans brushes need real raycasts on imported geometry.
        if (scanPrimary || surfacePickEnabled) {
          raycastMeshes.push(mesh);
        }
        fitMeshIndex.push({ object: mesh, toothKey: `imported-scan-${arch}`, arch });
        const positions = geometry.getAttribute("position");
        if (positions?.array) scanFrameSamples.push(positions.array as ArrayLike<number>);
      }
    }
    container.dataset.importedScanCount = String(importedScanMeshCount);
    container.dataset.preparedEdgeTransition = `upper=${edgeTransitionState.upper};lower=${edgeTransitionState.lower}`;
    container.dataset.originalScanLayer = String(
      Boolean(showOriginal && layers["original-scan"].visible),
    );
    container.dataset.scanFrameSamples = String(scanFrameSamples.length);

    // Target / proposed-setup ghost overlay (presentation only, not raycast).
    if (layers["proposed-setup"].visible && targetTeeth.length > 0) {
      for (const tooth of targetTeeth) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute(
          "position",
          new THREE.Float32BufferAttribute(float32PositionsFromVertices(tooth.vertices), 3),
        );
        geometry.setIndex(uint32IndicesFromFaces(tooth.faces));
        geometry.computeVertexNormals();
        const material = new THREE.MeshStandardMaterial({
          ...dentalMaterialProfiles.enamelGhost,
        });
        const mesh = new THREE.Mesh(geometry, material);
        const key = reviewToothKey(tooth);
        mesh.userData.presentationOnly = true;
        mesh.userData.role = "target-ghost";
        mesh.userData.toothRef = key;
        mesh.userData.toothKey = key;
        mesh.userData.instanceId = tooth.instanceId;
        mesh.userData.arch = tooth.arch;
        hierarchy.treatmentLayer.add(mesh);
      }
    }

    // UX-2R v5: paint ORIGINAL source mesh with per-vertex labels (no tooth extraction).
    const labeledSourceMeshes: THREE.Mesh[] = [];
    if (useLabeledSource) {
      let isolatedInstanceId: number | null = null;
      let selectedInstanceId: number | null = null;
      const isolateKey = isolatedToothKey ?? null;
      if (isolateKey) {
        const m = /instance:(\d+)/.exec(isolateKey);
        if (m) isolatedInstanceId = Number(m[1]);
      }
      if (selectedTooth) {
        const sm = /instance:(\d+)/.exec(selectedTooth);
        if (sm) selectedInstanceId = Number(sm[1]);
      }
      for (const archPack of labeledSourceArches ?? []) {
        if (archPack.arch === "upper" && !visibilityRef.current.effectiveShowUpper) continue;
        if (archPack.arch === "lower" && !visibilityRef.current.effectiveShowLower) continue;
        const geometry = new THREE.BufferGeometry();
        // PRESENTATION_DENTAL_MODEL positions when available; clinical vertices untouched.
        const renderVertices = resolveLabeledRenderVertices(archPack);
        const positionBuffer = layers.segmentation.visible
          ? smoothGingivaPresentationBuffer(
              renderVertices,
              archPack.faces,
              archPack.vertexLabels,
              { iterations: 6, lambda: 0.48, mu: -0.5 },
            )
          : float32PositionsFromVertices(renderVertices as number[][]);
        geometry.setAttribute("position", new THREE.Float32BufferAttribute(positionBuffer, 3));
        // PRESENTATION_ONLY index filter — source faces array stays complete in the package.
        const observedGingiva = extractObservedGingivaSurface(
          renderVertices,
          archPack.faces,
          archPack.vertexLabels,
          positionBuffer,
          {
            labels: archPack.faceLabels,
            sourceFaceIndices: archPack.sourceFaceIndices,
            observedFaceIndices: archPack.observedGingivaFaceIndices,
          },
        );
        const independentGingiva = gingivaSurfaceMode !== "existing";
        let faceMask = archPack.visibleFaceMask;
        if (independentGingiva && observedGingiva.sourceFaceIndices.length) {
          const observedFaceSet = new Set(observedGingiva.sourceFaceIndices);
          faceMask = archPack.faces.map(
            (_face: [number, number, number] | number[], faceIndex: number) => {
              const sourceFaceId = archPack.sourceFaceIndices?.[faceIndex] ?? faceIndex;
              return archPack.visibleFaceMask?.[faceIndex] !== false && !observedFaceSet.has(sourceFaceId);
            },
          );
        }
        const presentFaces = facesForPresentationMask(
          archPack.faces as number[][],
          faceMask,
        );
        geometry.setIndex(uint32IndicesFromFaces(presentFaces as number[][]));
        geometry.computeVertexNormals();
        const colorLabels = resolveLabeledColorLabels(archPack);
        const derivedBoundary =
          archPack.boundaryField && archPack.boundaryField.length === archPack.vertexLabels.length
            ? Float32Array.from(archPack.boundaryField)
            : buildPresentationBoundaryField(colorLabels, presentFaces as number[][]);
        const mode = resolveLabeledPresentationMode(archPack, derivedBoundary.length > 0);
        const colors = buildLabeledSourceColors(colorLabels, {
          mode,
          boundaryField: derivedBoundary,
          isolatedInstanceId,
          selectedInstanceId,
        });
        geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
        // Soft studio CAD material — porcelain enamel / coral gingiva via vertexColors.
        const material = new THREE.MeshPhysicalMaterial({
          ...enamelProfileForArch(archPack.arch),
          // Vertex colors already carry enamel and gingiva colors; white avoids multiplying
          // those display colors by the arch's base enamel tint.
          color: 0xffffff,
          vertexColors: true,
          wireframe: visibilityRef.current.wireframe,
          roughness: 0.44,
          metalness: 0.0,
          clearcoat: 0.28,
          clearcoatRoughness: 0.42,
          sheen: 0.18,
          sheenRoughness: 0.62,
          sheenColor: new THREE.Color(0xf0f3f4),
          envMapIntensity: 0.42,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.renderOrder = 1;
        mesh.userData.role = "labeled-source-surface";
        mesh.userData.arch = archPack.arch;
        mesh.userData.geometryClass =
          archPack.geometryClass ??
          (archPack.presentationVertices?.length
            ? "PRESENTATION_DENTAL_MODEL"
            : "ORIGINAL_SOURCE_LABELED");
        mesh.userData.truthState =
          archPack.presentationTruthState ?? archPack.truthState ?? "SEGMENTED";
        mesh.userData.clinicalTruthState = archPack.truthState ?? "SEGMENTED";
        mesh.userData.presentationOnlyBoundary = mode;
        mesh.userData.presentationScanMask = Boolean(archPack.visibleFaceMask?.length);
        mesh.userData.presentationDentalModel = Boolean(archPack.presentationVertices?.length);
        // Clinical labels for picking / identity — never presentation-only band.
        mesh.userData.vertexLabels = archPack.vertexLabels;
        mesh.userData.presentationVertexLabels = colorLabels;
        mesh.userData.boundaryField = derivedBoundary;
        mesh.userData.presentationMode = mode;
        prepareMeshForPicking(mesh);
        if (archPack.arch === "upper") hierarchy.upperTeeth.add(mesh);
        else hierarchy.lowerTeeth.add(mesh);
        raycastMeshes.push(mesh);
        labeledSourceMeshes.push(mesh);
        fitMeshIndex.push({
          object: mesh,
          toothKey: `labeled-source-${archPack.arch}`,
          arch: archPack.arch,
        });

        if (
          (gingivaSurfaceMode === "independent_observed" || gingivaSurfaceMode === "combined") &&
          observedGingiva.faceCount > 0
        ) {
          const gingivaGeometry = new THREE.BufferGeometry();
          // Both typed arrays are newly allocated by the extractor; source geometry and
          // tooth buffers remain immutable and cannot alias this presentation surface.
          gingivaGeometry.setAttribute(
            "position",
            new THREE.BufferAttribute(observedGingiva.positions, 3),
          );
          gingivaGeometry.setIndex(new THREE.BufferAttribute(observedGingiva.indices, 1));
          gingivaGeometry.computeVertexNormals();
          const gingivaMaterial = new THREE.MeshPhysicalMaterial({
            color: new THREE.Color(0xef817b),
            roughness: 0.52,
            metalness: 0,
            clearcoat: 0.16,
            clearcoatRoughness: 0.58,
            side: THREE.DoubleSide,
          });
          const gingivaMesh = new THREE.Mesh(gingivaGeometry, gingivaMaterial);
          gingivaMesh.castShadow = true;
          gingivaMesh.receiveShadow = true;
          gingivaMesh.renderOrder = 2;
          gingivaMesh.userData.role = "independent-observed-gingiva-presentation";
          gingivaMesh.userData.arch = archPack.arch;
          gingivaMesh.userData.presentationOnly = true;
          gingivaMesh.userData.provenance = observedGingiva.provenance;
          gingivaMesh.userData.sourceVertexIndices = observedGingiva.sourceVertexIndices;
          gingivaMesh.userData.sourceFaceIndices = observedGingiva.sourceFaceIndices;
          gingivaMesh.userData.sourcePositions = observedGingiva.sourcePositions;
          gingivaMesh.userData.sourceSha = archPack.sourceSha ?? null;
          gingivaMesh.userData.excludedMixedLabelFaces = observedGingiva.excludedMixedLabelFaces;
          gingivaMesh.userData.excludedUnknownLabelFaces = observedGingiva.excludedUnknownLabelFaces;
          gingivaMesh.userData.invalidSourceFaces = observedGingiva.invalidFaces;
          if (archPack.arch === "upper") hierarchy.upperTeeth.add(gingivaMesh);
          else hierarchy.lowerTeeth.add(gingivaMesh);
          presentationObjects.add(gingivaMesh);
        }

        const design = gingivaDesignProposals?.find(
          (candidate) =>
            candidate.arch === archPack.arch &&
            candidate.source_sha256 === archPack.sourceSha &&
            candidate.geometry_class === "PRESENTATION_ONLY_DESIGNED_GEOMETRY" &&
            candidate.clinical_geometry === false &&
            candidate.requires_review === true &&
            candidate.faces.length === candidate.face_provenance.length,
        );
        if (
          design &&
          (gingivaSurfaceMode === "designed" || gingivaSurfaceMode === "combined" || gingivaSurfaceMode === "s7_4") &&
          design.vertices.length >= 3 &&
          design.faces.length > 0
        ) {
          const patientSurface = design.face_provenance.every(
            (provenance) => provenance.kind === "designed_surface",
          );
          if (patientSurface) {
            const patientGeometry = new THREE.BufferGeometry();
            patientGeometry.setAttribute(
              "position",
              new THREE.Float32BufferAttribute(float32PositionsFromVertices(design.vertices), 3),
            );
            patientGeometry.setIndex(uint32IndicesFromFaces(design.faces));
            patientGeometry.computeVertexNormals();
            const patientMesh = new THREE.Mesh(
              patientGeometry,
              new THREE.MeshPhysicalMaterial({
                color: 0xef817b,
                roughness: 0.42,
                metalness: 0,
                clearcoat: 0.18,
                clearcoatRoughness: 0.45,
                side: THREE.DoubleSide,
              }),
            );
            patientMesh.castShadow = true;
            patientMesh.receiveShadow = true;
            patientMesh.renderOrder = 2;
            patientMesh.userData.role = "patient-gingiva";
            patientMesh.userData.arch = design.arch;
            patientMesh.userData.presentationOnly = true;
            patientMesh.userData.requiresReview = true;
            if (archPack.arch === "upper") hierarchy.upperTeeth.add(patientMesh);
            else hierarchy.lowerTeeth.add(patientMesh);
            presentationObjects.add(patientMesh);
            continue;
          }
          const categories = new Map<string, number[]>();
          design.face_provenance.forEach((provenance, faceIndex) => {
            const key = provenance.kind === "designed_papilla"
              ? "papilla"
              : provenance.synthetic
                ? "synthetic-collar"
                : "supported-collar";
            const indices = categories.get(key) ?? [];
            indices.push(...design.faces[faceIndex]);
            categories.set(key, indices);
          });
          const appearance: Record<string, { color: number; roughness: number }> = {
            "supported-collar": { color: 0xe98283, roughness: 0.48 },
            "synthetic-collar": { color: 0xc982bd, roughness: 0.48 },
            papilla: { color: 0xec8b9a, roughness: 0.42 },
          };
          const positions = float32PositionsFromVertices(design.vertices);
          for (const [kind, indices] of categories) {
            if (indices.length < 3) continue;
            const designGeometry = new THREE.BufferGeometry();
            designGeometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
            designGeometry.setIndex(uint32IndicesFromFaces(
              Array.from({ length: indices.length / 3 }, (_unused, index) =>
                indices.slice(index * 3, index * 3 + 3),
              ),
            ));
            designGeometry.computeVertexNormals();
            const style = appearance[kind] ?? appearance["supported-collar"]!;
            const designMesh = new THREE.Mesh(
              designGeometry,
              new THREE.MeshPhysicalMaterial({
                color: style.color,
                roughness: style.roughness,
                clearcoat: 0.25,
                side: THREE.DoubleSide,
              }),
            );
            designMesh.castShadow = true;
            designMesh.receiveShadow = true;
            designMesh.renderOrder = 3;
            designMesh.userData.role = `gingiva-design-${kind}`;
            designMesh.userData.arch = design.arch;
            designMesh.userData.presentationOnly = true;
            designMesh.userData.synthetic = kind !== "supported-collar";
            designMesh.userData.requiresReview = true;
            designMesh.userData.geometryAcceptance = design.acceptance_state;
            designMesh.userData.sourceSha = design.source_sha256;
            if (archPack.arch === "upper") hierarchy.upperTeeth.add(designMesh);
            else hierarchy.lowerTeeth.add(designMesh);
            presentationObjects.add(designMesh);
          }
        }

        const baseProposal = scanBaseDesignProposals?.find(
          (candidate) =>
            candidate.arch === archPack.arch &&
            candidate.source_sha256 === archPack.sourceSha &&
            candidate.geometry_class === "PRESENTATION_ONLY_DERIVED_GEOMETRY" &&
            candidate.clinical_geometry === false &&
            candidate.requires_review === true,
        );
        if (baseProposal?.vertices.length && baseProposal.faces.length) {
          const baseGeometry = new THREE.BufferGeometry();
          baseGeometry.setAttribute(
            "position",
            new THREE.Float32BufferAttribute(
              float32PositionsFromVertices(baseProposal.vertices),
              3,
            ),
          );
          baseGeometry.setIndex(uint32IndicesFromFaces(baseProposal.faces));
          baseGeometry.computeVertexNormals();
          const baseMesh = new THREE.Mesh(
            baseGeometry,
            new THREE.MeshPhysicalMaterial({
              // Match the observed gingiva surface; validity is shown in the
              // review panel, while the geometry remains a separate proposal.
              color: 0xef817b,
              roughness: 0.52,
              metalness: 0,
              side: THREE.DoubleSide,
            }),
          );
          baseMesh.castShadow = true;
          baseMesh.receiveShadow = true;
          baseMesh.renderOrder = -2;
          baseMesh.userData.role = "scan-base-design-preview";
          baseMesh.userData.arch = baseProposal.arch;
          baseMesh.userData.presentationOnly = true;
          baseMesh.userData.requiresReview = true;
          baseMesh.userData.acceptanceState = baseProposal.acceptance_state;
          baseMesh.userData.gatesAllPass = baseProposal.gates_all_pass;
          baseMesh.userData.scanIntegratedReady = baseProposal.scan_integrated_ready;
          baseMesh.userData.artifactSha256 = baseProposal.artifact_sha256;
          if (archPack.arch === "upper") hierarchy.upperGingiva.add(baseMesh);
          else hierarchy.lowerGingiva.add(baseMesh);
          presentationObjects.add(baseMesh);
        }

        // UX-2R v7/v8: PRESENTATION_ONLY cervical TG borders (not clinical truth).
        // Segment review uses soft boundary_field coloring; Line2 overlays appear
        // on Adjust/Verify so the default desk does not read as wireframe CAD debug.
        if (
          showCervicalBoundaryCurves &&
          archPack.cervicalBoundaryCurves?.chains?.length
        ) {
          const preferCad =
            archPack.cervicalBoundaryCurves.rendererStyle === "cad_line" ||
            Boolean(archPack.cervicalBoundaryCurves.harmonicCervicalFieldVersion);
          const boundaryGroup = buildCervicalBoundaryGroup(archPack.cervicalBoundaryCurves, {
            technical: experienceMode === "technical",
            selectedInstanceId,
            isolatedInstanceId,
            hiddenInstanceIds: visibilityRef.current.hiddenToothIds,
            radius: experienceMode === "technical" ? 0.08 : 0.12,
            // Doctor / v8 packages: CAD line. Technical + v7: tube diagnostics.
            rendererStyle:
              experienceMode === "technical" && !preferCad ? "tube" : "cad_line",
          });
          boundaryGroup.userData.arch = archPack.arch;
          if (archPack.arch === "upper") hierarchy.upperTeeth.add(boundaryGroup);
          else hierarchy.lowerTeeth.add(boundaryGroup);
          presentationObjects.add(boundaryGroup);
          refreshCervicalBoundaryResolution(
            boundaryGroup,
            container.clientWidth,
            container.clientHeight,
          );
        }
      }

      // Imported scans own the display frame in Prepare Scans, even when prior segmentation
      // results are cached. Otherwise the labeled-tooth branch wins and leaves an XY scan flat.
      const displayFrame = scanFrameSamples.length
        ? computeDentalDisplayFrame(scanFrameSamples)
        : computeDentalDisplayFrameFromLabeled(
            (labeledSourceArches ?? []).map((arch) => ({
              vertices: resolveLabeledRenderVertices(arch),
              vertexLabels: arch.vertexLabels,
            })),
          );
      hierarchy.allContent.rotation.set(
        displayFrame.pitchRadians ?? 0,
        displayFrame.yawRadians,
        displayFrame.rollRadians,
      );
      hierarchy.allContent.userData.dentalDisplayFrame = displayFrame;
    } else if (stage.teeth.length > 0) {
      // Same presentation frame for extracted-tooth fallback (still not clinical orient).
      const displayFrame = computeDentalDisplayFrame(
        stage.teeth.map((tooth) => tooth.vertices),
      );
      hierarchy.allContent.rotation.set(
        displayFrame.pitchRadians ?? 0,
        displayFrame.yawRadians,
        displayFrame.rollRadians,
      );
      hierarchy.allContent.userData.dentalDisplayFrame = displayFrame;
    } else if (scanFrameSamples.length > 0) {
      // Edit Scans: orient imported scans upright + facing forward.
      const displayFrame = computeDentalDisplayFrame(scanFrameSamples);
      hierarchy.allContent.rotation.y = displayFrame.yawRadians;
      hierarchy.allContent.rotation.x = displayFrame.pitchRadians ?? 0;
      hierarchy.allContent.rotation.z = displayFrame.rollRadians;
      hierarchy.allContent.userData.dentalDisplayFrame = displayFrame;
    }
    if (framingScan) {
      const pitch = hierarchy.allContent.rotation.x;
      hierarchy.allContent.rotation.set(pitch, 0, 0);
    }
    container.dataset.displayYaw = String(hierarchy.allContent.rotation.y);
    container.dataset.displayRoll = String(hierarchy.allContent.rotation.z);

    for (const tooth of stage.teeth) {
      if (!layers.segmentation.visible) continue;
      if (useLabeledSource) continue; // hide extracted fragments when source-labeled mode is active
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(float32PositionsFromVertices(tooth.vertices), 3),
      );
      geometry.setIndex(uint32IndicesFromFaces(tooth.faces));
      // Rendering-only normals on a copied buffer. Source tooth.vertices stay unchanged.
      geometry.computeVertexNormals();
      const baseProfile = enamelProfileFor(tooth.arch, toothPresentationRef.current);
      const material = createEnamelMaterial(
        tooth.arch,
        toothPresentationRef.current,
        visibilityRef.current.wireframe,
      );
      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.renderOrder = 1;
      const key = reviewToothKey(tooth);
      // Stable semantic identity on the mesh — never array index as source of truth.
      mesh.userData.toothRef = key;
      mesh.userData.toothKey = key;
      mesh.userData.instanceId = tooth.instanceId;
      mesh.userData.arch = tooth.arch;
      mesh.userData.validationStatus = tooth.validationStatus;
      mesh.userData.geometryClass = "PLANNED_MESH";
      prepareMeshForPicking(mesh);
      if (tooth.arch === "upper") hierarchy.upperTeeth.add(mesh);
      else hierarchy.lowerTeeth.add(mesh);
      raycastMeshes.push(mesh);
      fitMeshIndex.push({ object: mesh, toothKey: key, arch: tooth.arch });
      const identity = toothReviewLabel(tooth);
      const presentationText = presentationLabelsByKey
        ? (presentationLabelsByKey.get(identity.toothRef) ?? "")
        : doctorPresentationToothLabel({
            arch: identity.arch,
            unresolved: identity.unresolved,
            authoritativeText: identity.text,
          });
      const label = document.createElement("div");
      label.className = `stage-tooth-label is-${tooth.arch}${identity.unresolved ? " is-unresolved" : ""}`;
      label.textContent = presentationText;
      label.title = identity.unresolved
        ? `${identity.toothRef} · Unresolved identity`
        : identity.text;
      label.setAttribute("data-testid", `tooth-label-${tooth.instanceId}`);
      label.setAttribute("data-tooth-key", key);
      container.appendChild(label);
      labels.push(label);
      records.push({
        mesh,
        material,
        label,
        tooth,
        toothKey: key,
        colorTarget: new THREE.Color(profileColor(baseProfile.color, 0xf7f1e9)),
        emissiveTarget: new THREE.Color(0x000000),
        emissiveIntensityTarget: 0,
        opacityTarget: 1,
      });

      if (layers["movement-vectors"].visible) {
        const target = findMatchingTooth(targetTeeth, tooth);
        const endpoints = remainingMovementEndpoints(tooth, target);
        if (endpoints) {
          const vectorGeometry = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(...endpoints.start),
            new THREE.Vector3(...endpoints.end),
          ]);
          const vector = new THREE.Line(
            vectorGeometry,
            new THREE.LineBasicMaterial({
              ...dentalMaterialProfiles.movementVector,
              linewidth: 2,
            }),
          );
          vector.userData.presentationOnly = true;
          vector.userData.role = "movement-vector";
          vector.userData.toothKey = key;
          vector.userData.instanceId = tooth.instanceId;
          vector.userData.arch = tooth.arch;
          hierarchy.treatmentLayer.add(vector);
        }
      }
    }

    if (layers["gingiva-base"].visible && !useLabeledSource) {
      // R14.3 / Extrude prepared scan — presentation gingiva/base (not clinical teeth).
      // Accepted per arch only when it shares the tooth frame.
      const preparedBaseArches = new Set<"upper" | "lower">();
      const preparedBaseProfiles = new Map<
        "upper" | "lower",
        Readonly<THREE.MeshStandardMaterialParameters>
      >();
      const baseNormalStates: string[] = [];
      if (sceneGraph.showPreparedPresentationBase) {
        for (const arch of ["upper", "lower"] as const) {
          const preparedBase = preparedBaseGeometryByArch.get(arch);
          if (!preparedBase) continue;
          if (arch === "upper" && !layers["upper-teeth"].visible) continue;
          if (arch === "lower" && !layers["lower-teeth"].visible) continue;
          const { buffer, geometry: sharedGeometry } = preparedBase;
          const geometry = sharedGeometry.clone();
          if (!geometry.getAttribute("normal")) geometry.computeVertexNormals();
          // Verify only: coral material + crease-aware smoothed shading normals over the whole
          // base (render-time `normal` attribute on this clone; positions/topology untouched).
          // On any failure the base keeps today's material and facet normals.
          const shading = resolvePreparedBaseShading(
            geometry,
            buffer,
            reviewMaterials ? "verify" : "standard",
          );
          if (reviewMaterials) baseNormalStates.push(`${arch}:${shading.state}`);
          preparedBaseProfiles.set(arch, shading.profile);
          const material = new THREE.MeshStandardMaterial({
            ...shading.profile,
            wireframe: visibilityRef.current.wireframe,
          });
          material.side = THREE.DoubleSide;
          const mesh = new THREE.Mesh(geometry, material);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          mesh.userData.presentationOnly = true;
          mesh.userData.arch = arch;
          mesh.userData.role = "prepared-presentation-base";
          labelOccluderBases.push(mesh);
          mesh.userData.geometryClass = "DERIVED_PREPARED_R14";
          mesh.userData.clinicalGeometry = false;
          mesh.renderOrder = -2;
          if (arch === "upper") hierarchy.upperGingiva.add(mesh);
          else hierarchy.lowerGingiva.add(mesh);
          fitMeshIndex.push({
            object: mesh,
            toothKey: `prepared-presentation-${arch}`,
            arch,
          });
          preparedBaseArches.add(arch);
        }
      }
      container.dataset.preparedBaseArches = [...preparedBaseArches].join(",") || "none";
      container.dataset.verifyGingivaNormals = baseNormalStates.join(",") || "none";
      const gingivaArches = reconstructionGingivaArches({
        composition: {
          showPreparedPresentationBase: Boolean(sceneGraph.showPreparedPresentationBase),
          showReconstructionGingiva: Boolean(sceneGraph.preparedBaseKeepsGingiva),
        },
        preparedBaseArches,
      });
      // Labeled source mesh already includes observed gingiva regions — skip collar.
      // Build gingiva for both arches; arch/isolate filters toggle visibility later.
      const gingivaMeshes = resolveGingivaPresentation(stage.teeth, sceneGraph.realGingiva, {
        includeUpper: layers["upper-teeth"].visible && gingivaArches.upper,
        includeLower: layers["lower-teeth"].visible && gingivaArches.lower,
        hiddenToothIds: new Set(),
      }).filter((gingiva) =>
        verifyGingivaSourceAllowed(gingiva.source, Boolean(sceneGraph.showPreparedPresentationBase)),
      );
      for (const gingiva of gingivaMeshes) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute(
          "position",
          new THREE.Float32BufferAttribute(float32PositionsFromVertices(gingiva.vertices), 3),
        );
        geometry.setIndex(uint32IndicesFromFaces(gingiva.faces));
        geometry.computeVertexNormals();
        const profile = resolveGingivaPresentationProfile(
          gingiva.source,
          preparedBaseProfiles.get(gingiva.arch),
        );
        const material = new THREE.MeshStandardMaterial({ ...profile });
        material.side = THREE.DoubleSide;
        material.polygonOffset = true;
        material.polygonOffsetFactor = 1;
        material.polygonOffsetUnits = 1;
        const mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.userData.presentationOnly = true;
        mesh.userData.gingivaSource = gingiva.source;
        mesh.userData.arch = gingiva.arch;
        mesh.userData.role = "gingiva";
        mesh.userData.clinicalGeometry = false;
        mesh.renderOrder = -1;
        if (gingiva.arch === "upper") hierarchy.upperGingiva.add(mesh);
        else hierarchy.lowerGingiva.add(mesh);
      }

      // PRESENTATION_ONLY horseshoe bases (optional toggle).
      if (sceneGraph.showPresentationBase !== false) {
        for (const base of sceneGraph.presentationBases ?? []) {
          if (base.arch === "upper" && !layers["upper-teeth"].visible) continue;
          if (base.arch === "lower" && !layers["lower-teeth"].visible) continue;
          if (base.vertices.length < 8 || base.faces.length < 4) continue;
          const geometry = new THREE.BufferGeometry();
          geometry.setAttribute(
            "position",
            new THREE.Float32BufferAttribute(float32PositionsFromVertices(base.vertices), 3),
          );
          geometry.setIndex(uint32IndicesFromFaces(base.faces));
          geometry.computeVertexNormals();
          const material = new THREE.MeshStandardMaterial({
            color: 0xef817b,
            roughness: 0.52,
            metalness: 0,
            side: THREE.DoubleSide,
          });
          const mesh = new THREE.Mesh(geometry, material);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          mesh.userData.presentationOnly = true;
          mesh.userData.role = "presentation_base";
          mesh.userData.clinicalGeometry = false;
          mesh.userData.arch = base.arch;
          mesh.userData.baseArtifactSha256 = base.artifactSha256;
          mesh.userData.baseMethodVersion = base.methodVersion;
          mesh.renderOrder = -2;
          if (base.arch === "upper") hierarchy.upperGingiva.add(mesh);
          else hierarchy.lowerGingiva.add(mesh);
        }
      }
    }

    const refreshGhostHighlight = (selectedKey: string | null) => {
      hierarchy.treatmentLayer.traverse((object) => {
        if (!(object instanceof THREE.Mesh)) return;
        if (object.userData.role !== "target-ghost") return;
        const material = object.material;
        if (!(material instanceof THREE.MeshStandardMaterial)) return;
        const selected = selectedKey != null && object.userData.toothKey === selectedKey;
        const profile = selected ? dentalMaterialProfiles.enamelTarget : dentalMaterialProfiles.enamelGhost;
        material.color.set(profileColor(profile.color, selected ? 0xf7f1e6 : 0xd5ddd9));
        material.opacity = Number(profile.opacity ?? (selected ? 0.7 : 0.2));
        material.transparent = true;
        material.depthWrite = false;
      });
    };
    refreshGhostHighlight(null);

    const shadowCatcher = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.ShadowMaterial({ opacity: 0.34, transparent: true }),
    );
    shadowCatcher.rotation.x = -Math.PI / 2;
    shadowCatcher.receiveShadow = true;
    shadowCatcher.renderOrder = -1;
    presentationObjects.add(shadowCatcher);

    const configurePresentationDepth = (sphere: THREE.Sphere, bounds: THREE.Box3) => {
      const radius = Math.max(sphere.radius, 1);
      shadowCatcher.position.set(sphere.center.x, bounds.min.y - radius * 0.02, sphere.center.z);
      shadowCatcher.scale.set(radius * 5, radius * 5, 1);
      const keyLight = scene.getObjectByName("StudioKey");
      if (keyLight instanceof THREE.DirectionalLight) {
        keyLight.target.position.copy(sphere.center);
        scene.add(keyLight.target);
        const shadowExtent = radius * 2.4;
        keyLight.shadow.camera.left = -shadowExtent;
        keyLight.shadow.camera.right = shadowExtent;
        keyLight.shadow.camera.top = shadowExtent;
        keyLight.shadow.camera.bottom = -shadowExtent;
        keyLight.shadow.camera.near = 0.5;
        keyLight.shadow.camera.far = radius * 12;
        keyLight.shadow.camera.updateProjectionMatrix();
        keyLight.position.set(
          sphere.center.x + radius * 1.1,
          sphere.center.y + radius * 2.4,
          sphere.center.z + radius * 1.35,
        );
      }
    };

    type CameraTween = {
      active: boolean;
      startMs: number;
      fromPos: THREE.Vector3;
      toPos: THREE.Vector3;
      fromTarget: THREE.Vector3;
      toTarget: THREE.Vector3;
      fromNear: number;
      toNear: number;
      fromFar: number;
      toFar: number;
    };
    const cameraTween: CameraTween = {
      active: false,
      startMs: 0,
      fromPos: new THREE.Vector3(),
      toPos: new THREE.Vector3(),
      fromTarget: new THREE.Vector3(),
      toTarget: new THREE.Vector3(),
      fromNear: camera.near,
      toNear: camera.near,
      fromFar: camera.far,
      toFar: camera.far,
    };

    const easeInOutCubic = (t: number) =>
      t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

    const smoothCameraTo = (
      position: THREE.Vector3,
      target: THREE.Vector3,
      near = camera.near,
      far = camera.far,
    ) => {
      cameraTween.active = true;
      cameraTween.startMs = performance.now();
      cameraTween.fromPos.copy(camera.position);
      cameraTween.toPos.copy(position);
      cameraTween.fromTarget.copy(controls.target);
      cameraTween.toTarget.copy(target);
      cameraTween.fromNear = camera.near;
      cameraTween.toNear = near;
      cameraTween.fromFar = camera.far;
      cameraTween.toFar = far;
    };

    const fitFill = (request: FitRequest): number => {
      if (request.target === "selected") return PRESENTATION_FIT_FILL.selection;
      if (request.target === "arch") {
        return verifyPresentationMode
          ? PRESENTATION_FIT_FILL.verifyArch
          : PRESENTATION_FIT_FILL.arch;
      }
      if (framingScan) return PRESENTATION_FIT_FILL.scan;
      return verifyPresentationMode ? PRESENTATION_FIT_FILL.verify : PRESENTATION_FIT_FILL.case;
    };
    const visibleFitObjects = () =>
      fitMeshIndex.filter((item) => item.object.visible).map((item) => item.object);

    const applyFitResult = (request: FitRequest) => {
      hierarchy.allContent.updateMatrixWorld(true);
      const result = resolveFitBounds({
        request,
        meshes: fitMeshIndex,
        fallbackGroup: hierarchy.allContent,
      });
      if (!result) return;
      configurePresentationDepth(result.sphere, result.bounds);
      const direction =
        request.target === "selected"
          ? DENTAL_CAMERA_DIRECTIONS.selected.clone()
          : request.target === "arch" && request.arch === "lower"
            ? DENTAL_CAMERA_DIRECTIONS.lower.clone()
            : request.target === "arch" && request.arch === "upper"
              ? DENTAL_CAMERA_DIRECTIONS.upper.clone()
              : DENTAL_CAMERA_DIRECTIONS.front.clone();
      const metrics = framingViewportMetrics({
        width: container.clientWidth,
        height: container.clientHeight,
        scanPrimary: framingScan,
        fill: fitFill(request),
      });
      const framed = cameraPositionForBounds(
        result.bounds,
        direction,
        camera.fov,
        Math.max(metrics.aspect, 1e-4),
        metrics.fill,
      );
      const { near, far } = nearFarForSphere(framed.sphere);
      cameraHardLockUntil = 0;
      lockedPose = null;
      smoothCameraTo(framed.position, framed.target, near, far);
      cameraPoseRef.current = {
        position: framed.position.clone(),
        target: framed.target.clone(),
        near,
        far,
        framed: true,
        frameHeight: Math.max(1, container.clientHeight),
        frameWidth: Math.max(1, container.clientWidth),
        frameKey: `${cameraFrameKey}:r${PRESENTATION_FIT_REVISION}:scan${framingScan ? 1 : 0}`,
      };
      container.dataset.cameraPos = `${framed.position.x.toFixed(2)},${framed.position.y.toFixed(2)},${framed.position.z.toFixed(2)}`;
      container.dataset.cameraTarget = `${framed.target.x.toFixed(2)},${framed.target.y.toFixed(2)},${framed.target.z.toFixed(2)}`;
      container.dataset.frameReason = `explicit-fit-${request.target}${request.arch ? `-${request.arch}` : ""}`;
    };

    const fit = (request: FitRequest = { target: "case" }) => applyFitResult(request);
    const setView = (view: CameraPresetId) => {
      // Explicit doctor view controls must break restore hard-lock.
      cameraHardLockUntil = 0;
      lockedPose = null;
      if (view === "full_case") {
        applyFitResult({ target: "case" });
        return;
      }
      if (view === "selected") {
        const keys = multiSelectedRef.current.length
          ? [...multiSelectedRef.current]
          : selectedToothRef.current
            ? [selectedToothRef.current]
            : [];
        if (keys.length === 0) {
          applyFitResult({ target: "case" });
          return;
        }
        applyFitResult({ target: "selected", selectedKey: keys[0], selectedKeys: keys });
        return;
      }
      if (view === "upper" || view === "lower") {
        applyFitResult({ target: "arch", arch: view });
        return;
      }
      const visible = visibleFitObjects();
      const bounds =
        visible.length > 0 ? computeObjectBounds(visible) : new THREE.Box3().setFromObject(hierarchy.allContent);
      if (bounds.isEmpty()) return;
      const baseFill =
        view === "front" ||
        view === "three_quarter" ||
        view === "back" ||
        view === "left" ||
        view === "right"
          ? framingScan
            ? PRESENTATION_FIT_FILL.scan
            : verifyPresentationMode
              ? PRESENTATION_FIT_FILL.verify
              : PRESENTATION_FIT_FILL.case
          : verifyPresentationMode
            ? PRESENTATION_FIT_FILL.verifyArch
            : PRESENTATION_FIT_FILL.arch;
      const metrics = framingViewportMetrics({
        width: container.clientWidth,
        height: container.clientHeight,
        scanPrimary: framingScan,
        fill: baseFill,
      });
      const framed = cameraPositionForBounds(
        bounds,
        PRESET_DIRECTIONS[view] ?? DENTAL_CAMERA_DIRECTIONS.fullCase,
        camera.fov,
        Math.max(metrics.aspect, 1e-4),
        metrics.fill,
      );
      const { near, far } = nearFarForSphere(framed.sphere);
      smoothCameraTo(framed.position, framed.target, near, far);
      cameraPoseRef.current = {
        position: framed.position.clone(),
        target: framed.target.clone(),
        near,
        far,
        framed: true,
        frameHeight: Math.max(1, container.clientHeight),
        frameWidth: Math.max(1, container.clientWidth),
        frameKey: `${cameraFrameKey}:r${PRESENTATION_FIT_REVISION}:scan${framingScan ? 1 : 0}`,
      };
      container.dataset.cameraPos = `${framed.position.x.toFixed(2)},${framed.position.y.toFixed(2)},${framed.position.z.toFixed(2)}`;
      container.dataset.cameraTarget = `${framed.target.x.toFixed(2)},${framed.target.y.toFixed(2)},${framed.target.z.toFixed(2)}`;
      container.dataset.frameReason = `explicit-preset-${view}`;
    };
    const reset = () => applyFitResult({ target: "case" });

    fitRef.current = fit;
    resetRef.current = reset;
    viewRef.current = setView;

    const applyVisibility = () => {
      const filters = visibilityRef.current;
      setArchGroupVisibility(hierarchy, "upper", filters.effectiveShowUpper);
      setArchGroupVisibility(hierarchy, "lower", filters.effectiveShowLower);
      records.forEach((record) => {
        const visible = toothPassesFilter(record.tooth);
        record.mesh.visible = visible;
        record.material.wireframe = filters.wireframe;
        record.material.transparent = filters.wireframe || record.material.transparent;
        record.label.style.visibility = visible ? "visible" : "hidden";
      });
      hierarchy.treatmentLayer.traverse((object) => {
        if (object.userData.role === "target-ghost" || object.userData.role === "movement-vector") {
          const arch = object.userData.arch as "upper" | "lower" | undefined;
          const instanceId = object.userData.instanceId as number | undefined;
          const toothKey = object.userData.toothKey as string | undefined;
          let visible = true;
          if (arch === "upper" && !filters.effectiveShowUpper) visible = false;
          if (arch === "lower" && !filters.effectiveShowLower) visible = false;
          if (instanceId != null && filters.hiddenToothIds.has(instanceId)) visible = false;
          if (filters.isolatedToothKey && toothKey && toothKey !== filters.isolatedToothKey) {
            visible = false;
          }
          object.visible = visible;
        }
      });
      originalObjects.traverse((object) => {
        if (object.userData.role !== "original-scan") return;
        const arch = object.userData.arch as "upper" | "lower";
        object.visible =
          arch === "upper" ? filters.effectiveShowUpper : filters.effectiveShowLower;
      });
      // Isolate mode: hide gingiva so a single tooth reads clearly.
      hierarchy.upperGingiva.visible =
        filters.effectiveShowUpper && filters.isolatedToothKey == null;
      hierarchy.lowerGingiva.visible =
        filters.effectiveShowLower && filters.isolatedToothKey == null;
      // UX-2R v7/v8 cervical borders — hide per instance without rebuilding geometry.
      const visitBoundary = (root: THREE.Object3D) => {
        root.traverse((object) => {
          if (
            object.userData.role !== "cervical-boundary-ribbon" &&
            object.userData.role !== "cervical-boundary-line" &&
            object.userData.role !== "cervical-boundary-cad-line"
          ) {
            return;
          }
          const instanceId = object.userData.instanceId as number | undefined;
          let visible = true;
          if (instanceId != null && filters.hiddenToothIds.has(instanceId)) visible = false;
          if (filters.isolatedToothKey) {
            const m = /instance:(\d+)/.exec(filters.isolatedToothKey);
            if (m && instanceId != null && Number(m[1]) !== instanceId) visible = false;
          }
          object.visible = visible;
        });
      };
      visitBoundary(hierarchy.upperTeeth);
      visitBoundary(hierarchy.lowerTeeth);
    };
    applyVisibilityRef.current = applyVisibility;

    const applyVisuals = () => {
      const liveSelected = selectedToothRef.current;
      const multi = new Set(multiSelectedRef.current);
      const hovered = hoveredKeyRef.current;
      const filters = visibilityRef.current;
      const presentation = toothPresentationRef.current;
      records.forEach((record) => {
        const selectedTooth = liveSelected != null && toothMatchesKey(record.tooth, liveSelected);
        const selected = selectionHighlightRef.current && selectedTooth;
        const multiSelected =
          selectionHighlightRef.current && !selectedTooth && multi.has(record.toothKey);
        const hoveredTooth = !selectedTooth && hovered === record.toothKey;
        // Identity unresolved is communicated by labels/chips — not mesh tint (UX-2).
        const style = toothVisualStyle({
          arch: record.tooth.arch,
          selected,
          hovered: hoveredTooth,
          multiSelected,
          validationStatus: record.tooth.validationStatus,
          truthState: null,
          presentation,
        });
        applyEnamelLayers(record.material, enamelProfileFor(record.tooth.arch, presentation));
        record.colorTarget.set(style.color);
        record.emissiveTarget.set(style.emissive);
        record.emissiveIntensityTarget = style.emissiveIntensity;
        record.opacityTarget = style.opacity;
        record.material.roughness = style.roughness;
        record.material.envMapIntensity = style.envMapIntensity;
        record.material.transparent = style.transparent || filters.wireframe;
        record.material.wireframe = filters.wireframe;
        record.label.classList.toggle(
          "is-selected",
          selectionHighlightRef.current && selectedTooth,
        );
        record.label.classList.toggle("is-hovered", hoveredTooth);
      });
      // Labeled-source selection: update vertex colors without rebuilding geometry.
      let selectedInstanceId: number | null = null;
      let hoveredInstanceId: number | null = null;
      let isolatedInstanceId: number | null = null;
      if (selectionHighlightRef.current && liveSelected) {
        const sm = /instance:(\d+)/.exec(liveSelected);
        if (sm) selectedInstanceId = Number(sm[1]);
      }
      if (hovered) {
        const hm = /instance:(\d+)/.exec(hovered);
        if (hm) hoveredInstanceId = Number(hm[1]);
      }
      if (filters.isolatedToothKey) {
        const im = /instance:(\d+)/.exec(filters.isolatedToothKey);
        if (im) isolatedInstanceId = Number(im[1]);
      }
      for (const mesh of labeledSourceMeshes) {
        const labels = (mesh.userData.presentationVertexLabels ??
          mesh.userData.vertexLabels) as number[] | undefined;
        const boundaryField = mesh.userData.boundaryField as Float32Array | number[] | undefined;
        const mode = mesh.userData.presentationMode as LabeledSourceArch["presentationBoundary"];
        if (!labels || !mesh.geometry.getAttribute("color")) continue;
        const colors = buildLabeledSourceColors(labels, {
          mode: mode ?? "boundary_field",
          boundaryField,
          isolatedInstanceId,
          selectedInstanceId,
          hoveredInstanceId,
        });
        const attr = mesh.geometry.getAttribute("color") as THREE.BufferAttribute;
        attr.array.set(colors);
        attr.needsUpdate = true;
      }
      refreshGhostHighlight(liveSelected);
    };
    applyVisualsRef.current = applyVisuals;

    const pointer = new THREE.Vector2();
    const raycaster = new THREE.Raycaster();
    let pointerDown: { x: number; y: number } | null = null;

    const selectableCentroids = (view: THREE.Camera): SelectableCentroid[] => {
      const list: SelectableCentroid[] = [];
      for (const record of recordsRef.current) {
        const allowed = gizmoAttachAllowed(record.mesh.userData);
        const centroid = toothDisplayCentroid(record.tooth);
        const projected = new THREE.Vector3(centroid[0], centroid[1], centroid[2]).project(view);
        list.push({
          toothKey: record.toothKey,
          ndc: { x: projected.x, y: projected.y },
          presentationOnly: !allowed,
          hasSurface: allowed && record.tooth.vertices.length > 0,
        });
      }
      for (const mesh of fv04MeshesRef.current) {
        const allowed = gizmoAttachAllowed(mesh.userData);
        const bounds = new THREE.Box3().setFromObject(mesh);
        const center = bounds.isEmpty() ? mesh.position.clone() : bounds.getCenter(new THREE.Vector3());
        const projected = center.project(view);
        list.push({
          toothKey: String(mesh.userData.cadInstanceId ?? mesh.name),
          ndc: { x: projected.x, y: projected.y },
          presentationOnly: !allowed,
          hasSurface: allowed && !bounds.isEmpty(),
        });
      }
      return list;
    };
    const handlePointerDown = (event: PointerEvent) => {
      pointerDown = { x: event.clientX, y: event.clientY };
      if (regionModeRef.current === "off") return;
      controls.enabled = false;
      regionStartRef.current = {
        x: event.clientX,
        y: event.clientY,
        points: [{ x: event.clientX, y: event.clientY }],
      };
      setRegionDrag({
        mode: regionModeRef.current,
        x0: event.clientX,
        y0: event.clientY,
        x1: event.clientX,
        y1: event.clientY,
        points: [{ x: event.clientX, y: event.clientY }],
      });
    };
    const handlePointerMove = (event: PointerEvent) => {
      if (regionStartRef.current && regionModeRef.current !== "off") {
        regionStartRef.current.points.push({ x: event.clientX, y: event.clientY });
        setRegionDrag({
          mode: regionModeRef.current,
          x0: regionStartRef.current.x,
          y0: regionStartRef.current.y,
          x1: event.clientX,
          y1: event.clientY,
          points: regionStartRef.current.points,
        });
        return;
      }
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      const hit = pickToothFromPointer(raycaster, camera, pointer, raycastMeshes, {
        preferBvh: true,
      });
      const nextHover = hit?.toothKey ?? null;
      if (nextHover !== hoveredKeyRef.current) {
        hoveredKeyRef.current = nextHover;
        hoverRef.current?.(nextHover);
        applyVisuals();
      }
    };
    const handlePointerUp = (event: PointerEvent) => {
      if (!pointerDown) return;
      const dx = event.clientX - pointerDown.x;
      const dy = event.clientY - pointerDown.y;
      pointerDown = null;
      if (regionModeRef.current !== "off" && regionStartRef.current) {
        const start = regionStartRef.current;
        regionStartRef.current = null;
        controls.enabled = true;
        setRegionDrag(null);
        const bounds = renderer.domElement.getBoundingClientRect();
        const toNdc = (x: number, y: number): NdcPoint => ({
          x: ((x - bounds.left) / Math.max(bounds.width, 1)) * 2 - 1,
          y: -((y - bounds.top) / Math.max(bounds.height, 1)) * 2 + 1,
        });
        const selectable = selectableCentroids(camera);
        const result =
          regionModeRef.current === "lasso"
            ? lassoSelect(start.points.map((point) => toNdc(point.x, point.y)), selectable)
            : boxSelect(toNdc(start.x, start.y), toNdc(event.clientX, event.clientY), selectable);
        setRegionNote(regionReadout(regionModeRef.current, result));
        onRegionSelectRef.current?.(result.selected);
        return;
      }
      if (transformControls.dragging || transformControls.axis) return;
      // Ignore drag-orbits as clicks.
      if (dx * dx + dy * dy > 25) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      if (measureOnRef.current) {
        const derivedHit = pickFv04DerivedInstance(
          raycaster,
          camera,
          pointer,
          fv04MeshesRef.current,
        );
        if (derivedHit) {
          recordMeasureRef.current({
            position: [derivedHit.point.x, derivedHit.point.y, derivedHit.point.z],
            geometryClass: "DERIVED_GEOMETRY",
            sourceId: derivedHit.instanceId,
          });
          return;
        }
        const toothHit = pickToothFromPointer(raycaster, camera, pointer, raycastMeshes, {
          preferBvh: true,
        });
        const toothData = toothHit?.object.userData as { geometryClass?: string; toothKey?: string };
        if (toothHit && toothData.geometryClass === "PLANNED_MESH" && toothData.toothKey) {
          recordMeasureRef.current({
            position: [toothHit.point.x, toothHit.point.y, toothHit.point.z],
            geometryClass: "PLANNED_MESH",
            sourceId: toothData.toothKey,
          });
          return;
        }
        const presentationHit = pickFv04Instance(raycaster, camera, pointer, fv04MeshesRef.current);
        recordMeasureRef.current(
          null,
          presentationHit ? "presentation_geometry_excluded" : "surface_geometry_absent",
        );
        return;
      }
      const cadHit = pickFv04Instance(raycaster, camera, pointer, fv04MeshesRef.current);
      if (cadHit) {
        onFv04PickRef.current?.(cadHit.instanceId);
        return;
      }
      const attachmentHits = raycaster.intersectObjects(attachmentMeshesRef.current, false);
      const attachmentHit = attachmentHits[0];
      if (attachmentHit) {
        const lineageId = String(attachmentHit.object.userData.lineageId ?? "");
        if (lineageId) attachmentSelectRef.current?.(lineageId);
        return;
      }
      const editor = attachmentEditorRef.current;
      if (editor?.placeArmed) {
        const surfaceHits = raycaster.intersectObjects(raycastMeshes, false);
        const surfaceHit = surfaceHits.find((item) => {
          const data = item.object.userData as { geometryClass?: string; presentationOnly?: boolean };
          return data.geometryClass === "PLANNED_MESH" && !data.presentationOnly;
        });
        attachmentPlaceRef.current?.(surfaceHit ? clickSurfaceAnchor(surfaceHit) : null);
        return;
      }
      if (surfacePickEnabledRef.current && surfacePickRef.current) {
        const surfaceHits = raycaster.intersectObjects(raycastMeshes, false);
        // Brush/marker strokes land on what the doctor sees (Isolate hides neighbours).
        const surfaceHit = surfaceHits.find((item) => isRenderedVisible(item.object));
        if (surfaceHit) {
          const archRaw = String(
            (surfaceHit.object.userData as { arch?: string }).arch ?? "",
          );
          const arch = archRaw === "lower" ? "lower" : archRaw === "upper" ? "upper" : null;
          if (arch) {
            const n = surfaceHit.face?.normal
              ? surfaceHit.face.normal.clone().transformDirection(surfaceHit.object.matrixWorld)
              : new THREE.Vector3(0, 1, 0);
            const local = surfaceHit.object.worldToLocal(surfaceHit.point.clone());
            surfacePickRef.current({
              point: [surfaceHit.point.x, surfaceHit.point.y, surfaceHit.point.z],
              sourcePoint: [local.x, local.y, local.z],
              normal: [n.x, n.y, n.z],
              arch,
            });
            return;
          }
        }
      }
      const hit = pickToothFromPointer(raycaster, camera, pointer, raycastMeshes, {
        preferBvh: true,
      });
      if (hit?.toothKey) {
        selectRef.current(hit.toothKey, {
          additive: event.shiftKey || event.ctrlKey || event.metaKey,
        });
      } else clearSelectRef.current?.();
    };
    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointermove", handlePointerMove);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    let animationFrame = 0;
    const labelPoint = new THREE.Vector3();
    const labelRaycaster = new THREE.Raycaster();
    (labelRaycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true;
    let labelBasesPrepared = false;
    let anchorPoseKey = "";
    let anchorOccluders: THREE.Mesh[] = [];
    let anchorBases: THREE.Mesh[] = [];
    const anchorSphere = new Map<ToothRecord, THREE.Sphere | null>();
    const anchorCentroid = new THREE.Vector3();
    const anchorCache = new Map<ToothRecord, { key: string; point: THREE.Vector3 | null }>();
    const surfaceAnchorFor = (
      record: ToothRecord,
      centroid: THREE.Vector3,
      poseKey: string,
    ): THREE.Vector3 | null => {
      const cached = anchorCache.get(record);
      if (cached && cached.key === poseKey) return cached.point;
      let sphere = anchorSphere.get(record);
      if (sphere === undefined) {
        const geometry = record.mesh.geometry;
        if (!geometry.boundingSphere) geometry.computeBoundingSphere();
        sphere = geometry.boundingSphere ? geometry.boundingSphere.clone() : null;
        anchorSphere.set(record, sphere);
      }
      // Aim at the mesh as rendered (its world transform), not at the tooth record's centroid.
      if (sphere) anchorCentroid.copy(sphere.center).applyMatrix4(record.mesh.matrixWorld);
      else anchorCentroid.copy(centroid);
      const radius = sphere ? sphere.radius * record.mesh.matrixWorld.getMaxScaleOnAxis() : 0;
      // Centre the number on the crown as drawn now (its on-screen extent), not a stored centre.
      const point = surfaceLabelAnchor({
        raycaster: labelRaycaster,
        camera,
        centroid: anchorCentroid,
        tooth: record.mesh,
        occluders: anchorOccluders,
        bases: anchorBases,
        radius,
        screenBounds: crownScreenBounds(record.mesh, camera),
      });
      anchorCache.set(record, { key: poseKey, point });
      return point;
    };
    const animate = () => {
      if (pauseRenderingRef.current) {
        animationFrame = requestAnimationFrame(animate);
        return;
      }
      if (performance.now() < cameraHardLockUntil && lockedPose) {
        cameraTween.active = false;
        camera.position.copy(lockedPose.position);
        controls.target.copy(lockedPose.target);
      } else if (cameraTween.active) {
        const t = Math.min(1, (performance.now() - cameraTween.startMs) / CAMERA_TRANSITION_MS);
        const e = easeInOutCubic(t);
        camera.position.lerpVectors(cameraTween.fromPos, cameraTween.toPos, e);
        controls.target.lerpVectors(cameraTween.fromTarget, cameraTween.toTarget, e);
        camera.near = THREE.MathUtils.lerp(cameraTween.fromNear, cameraTween.toNear, e);
        camera.far = THREE.MathUtils.lerp(cameraTween.fromFar, cameraTween.toFar, e);
        camera.updateProjectionMatrix();
        if (t >= 1) cameraTween.active = false;
      }
      controls.update();
      if (!cameraTween.active && !(performance.now() < cameraHardLockUntil && lockedPose)) {
        const pose = cameraPoseRef.current;
        if (pose?.framed) {
          pose.position.copy(camera.position);
          pose.target.copy(controls.target);
          pose.near = camera.near;
          pose.far = camera.far;
        }
      }
      const filters = visibilityRef.current;
      const liveSelected = selectedToothRef.current;
      const multi = multiSelectedRef.current;
      const hovered = hoveredKeyRef.current;
      let visibleToothCount = 0;
      for (const record of records) {
        if (record.mesh.visible) visibleToothCount += 1;
      }
      if (surfaceLabelsRef.current) {
        if (!labelBasesPrepared) {
          labelBasesPrepared = true;
          for (const base of labelOccluderBases) prepareMeshForPicking(base);
        }
        camera.updateMatrixWorld();
        scene.updateMatrixWorld();
        const visibleMask = records.map((record) => (visibleInScene(record.mesh) ? "1" : "0")).join("");
        const placement = records
          .map((record) => {
            const m = record.mesh.matrixWorld.elements;
            return `${m[12].toFixed(3)}/${m[13].toFixed(3)}/${m[14].toFixed(3)}`;
          })
          .join(";");
        const nextKey = [
          ...camera.matrixWorld.elements.map((value) => value.toFixed(4)),
          camera.projectionMatrix.elements[0].toFixed(5),
          camera.projectionMatrix.elements[5].toFixed(5),
          visibleMask,
          placement,
          labelOccluderBases.map((base) => (visibleInScene(base) ? "1" : "0")).join(""),
        ].join(",");
        if (nextKey !== anchorPoseKey) {
          anchorPoseKey = nextKey;
          anchorOccluders = records.map((record) => record.mesh).filter(visibleInScene);
          anchorBases = labelOccluderBases.filter(visibleInScene);
        }
      }
      records.forEach((record) => {
        record.material.color.lerp(record.colorTarget, SELECTION_LERP);
        record.material.emissive.lerp(record.emissiveTarget, SELECTION_LERP);
        record.material.emissiveIntensity = THREE.MathUtils.lerp(
          record.material.emissiveIntensity,
          record.emissiveIntensityTarget,
          SELECTION_LERP,
        );
        record.material.opacity = THREE.MathUtils.lerp(
          record.material.opacity,
          record.opacityTarget,
          SELECTION_LERP,
        );
        const centroid = toothDisplayCentroid(record.tooth);
        labelPoint.set(centroid[0], centroid[1], centroid[2]);
        let surfaceVisible = true;
        if (surfaceLabelsRef.current) {
          const anchor = surfaceAnchorFor(record, labelPoint, anchorPoseKey);
          surfaceVisible = anchor !== null;
          if (anchor) labelPoint.copy(anchor);
        }
        labelPoint.project(camera);
        const point = labelPoint;
        const labelX = (point.x * 0.5 + 0.5) * container.clientWidth;
        if (surfaceLabelsRef.current) {
          const labelY = (-point.y * 0.5 + 0.5) * container.clientHeight;
          record.label.style.transform = `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`;
        } else {
          const labelY = (-point.y * 0.5 + 0.5) * container.clientHeight;
          record.label.style.transform = `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`;
        }
        const onScreen = point.z < 1 && point.z > -1 && Math.abs(point.x) <= 1.02 && Math.abs(point.y) <= 1.02;
        const selectedNow = liveSelected != null && toothMatchesKey(record.tooth, liveSelected);
        const labelVisible =
          record.mesh.visible &&
          surfaceVisible &&
          onScreen &&
          layers["tooth-labels"].visible &&
          Boolean(record.label.textContent?.trim()) &&
          resolveLabelVisibility({
            mode: labelModeRef.current,
            selected: selectedNow,
            hovered: hovered === record.toothKey,
            multiSelected: !selectedNow && multi.includes(record.toothKey),
            singleArchIsolated: filters.effectiveShowUpper !== filters.effectiveShowLower,
            visibleToothCount,
            occlusionSafe: surfaceLabelsRef.current,
          });
        record.label.style.display = labelVisible ? "block" : "none";
      });
      renderer.render(scene, camera);
      viewCube?.render();
      animationFrame = requestAnimationFrame(animate);
    };
    // Do not start the loop until the initial camera pose is applied — otherwise
    // OrbitControls.update() can run while the camera is still at the origin and
    // lock an inside-the-mesh view (empty black viewport with draw calls > 0).

    ghostHighlightRef.current = refreshGhostHighlight;
    applyVisibility();
    applyVisuals();

    const MIN_USABLE_VIEWPORT_PX = 64;
    const activeFrameKey = `${cameraFrameKey}:r${PRESENTATION_FIT_REVISION}:scan${framingScan ? 1 : 0}`;
    let cameraHardLockUntil = 0;
    const applyCameraPoseNow = (
      position: THREE.Vector3,
      target: THREE.Vector3,
      near: number,
      far: number,
      frameHeight: number,
      frameWidth: number,
      reason = "pose",
    ) => {
      cameraTween.active = false;
      camera.position.copy(position);
      controls.target.copy(target);
      camera.near = near;
      camera.far = far;
      camera.updateProjectionMatrix();
      controls.update();
      cameraPoseRef.current = {
        position: position.clone(),
        target: target.clone(),
        near,
        far,
        framed: true,
        frameHeight,
        frameWidth,
        frameKey: activeFrameKey,
      };
      container.dataset.cameraPos = `${position.x.toFixed(2)},${position.y.toFixed(2)},${position.z.toFixed(2)}`;
      container.dataset.cameraTarget = `${target.x.toFixed(2)},${target.y.toFixed(2)},${target.z.toFixed(2)}`;
      container.dataset.fitMeshCount = String(fitMeshIndex.length);
      container.dataset.cameraFrameKey = activeFrameKey;
      container.dataset.frameReason = reason;
    };
    const frameCaseNow = (reason = "frame-case"): boolean => {
      if (performance.now() < cameraHardLockUntil && !reason.startsWith("explicit")) {
        container.dataset.frameReason = `locked-${reason}`;
        return false;
      }
      const width = Math.max(1, container.clientWidth);
      const height = Math.max(1, container.clientHeight);
      camera.aspect = width / Math.max(height, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      if (width < MIN_USABLE_VIEWPORT_PX || height < MIN_USABLE_VIEWPORT_PX) {
        container.dataset.frameReason = `blocked-${reason}`;
        return false;
      }
      hierarchy.allContent.updateMatrixWorld(true);
      const result = resolveFitBounds({
        request: { target: "case" },
        meshes: fitMeshIndex,
        fallbackGroup: hierarchy.allContent,
      });
      if (!result) {
        container.dataset.frameReason = `empty-${reason}`;
        return false;
      }
      configurePresentationDepth(result.sphere, result.bounds);
      const metrics = framingViewportMetrics({
        width,
        height,
        scanPrimary: framingScan,
        fill: framingScan ? PRESENTATION_FIT_FILL.scan : PRESENTATION_FIT_FILL.case,
      });
      const framed = cameraPositionForBounds(
        result.bounds,
        DENTAL_CAMERA_DIRECTIONS.front.clone(),
        camera.fov,
        Math.max(metrics.aspect, 1e-4),
        metrics.fill,
      );
      const depth = nearFarForSphere(framed.sphere);
      applyCameraPoseNow(framed.position, framed.target, depth.near, depth.far, height, width, reason);
      return true;
    };

    let restoredPreservedPose = false;
    let lockedPose: { position: THREE.Vector3; target: THREE.Vector3 } | null = null;
    {
      const preserved = cameraPoseRef.current;
      const preservedUsable =
        Boolean(preserved?.framed) &&
        (preserved?.frameHeight ?? 0) >= MIN_USABLE_VIEWPORT_PX &&
        preserved?.frameKey === activeFrameKey;
      if (preservedUsable && preserved) {
        const width = Math.max(1, container.clientWidth);
        const height = Math.max(1, container.clientHeight);
        camera.aspect = width / Math.max(height, 1);
        renderer.setSize(width, height);
        applyCameraPoseNow(
          preserved.position,
          preserved.target,
          preserved.near,
          preserved.far,
          height,
          width,
          "restore-preserved",
        );
        restoredPreservedPose = true;
        lockedPose = {
          position: preserved.position.clone(),
          target: preserved.target.clone(),
        };
        cameraHardLockUntil = performance.now() + 12000;
        container.dataset.preserveHit = "yes";
      } else {
        container.dataset.preserveHit = "no";
        container.dataset.preserveDetail = JSON.stringify({
          framed: preserved?.framed ?? null,
          fh: preserved?.frameHeight ?? null,
          pk: preserved?.frameKey ?? null,
          ak: activeFrameKey,
          hasPose: Boolean(preserved),
        });
        frameCaseNow("initial-or-invalid-key");
      }
    }

    let homeBtn: HTMLButtonElement | null = null;
    if (viewCube) {
      homeBtn = document.createElement("button");
      homeBtn.type = "button";
      homeBtn.className = "cad-view-home-btn";
      homeBtn.dataset.testid = "view-cube-home";
      homeBtn.textContent = "Home";
      homeBtn.setAttribute("aria-label", "Home view");
      homeBtn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        cameraHardLockUntil = 0;
        lockedPose = null;
        const select = doctorCube ? viewCubeSelectRef.current : undefined;
        if (select) {
          select("home");
          return;
        }
        frameCaseNow("explicit-home");
      });
      container.appendChild(homeBtn);
    }

    const clearCameraHardLock = () => {
      cameraHardLockUntil = 0;
      lockedPose = null;
    };
    controls.addEventListener("start", clearCameraHardLock);

    animate();

    const liveSelected = selectedToothRef.current;
    const liveSelectedRecord = records.find(({ tooth }) =>
      liveSelected != null ? toothMatchesKey(tooth, liveSelected) : false,
    );
    if (liveSelectedRecord) transformControls.attach(liveSelectedRecord.mesh);
    else transformControls.detach();
    setSceneGeneration((generation) => generation + 1);

    let lastViewportHeight = container.clientHeight;
    let lastViewportWidth = container.clientWidth;
    // Prep/brush remounts restore the camera. ResizeObserver then fires as the new
    // canvas mounts and can auto-Fit (looks like tool zoom). Only reframe from
    // ResizeObserver when the viewport becomes usable; user window resizes still
    // reframe via the window listener.
    let suppressResizeReframes = restoredPreservedPose ? 8 : 0;
    const handleResize = (source: "observer" | "window" | "settle" = "observer") => {
      const width = Math.max(1, container.clientWidth);
      const height = Math.max(1, container.clientHeight);
      const becameUsable =
        (lastViewportHeight < MIN_USABLE_VIEWPORT_PX || lastViewportWidth < MIN_USABLE_VIEWPORT_PX) &&
        height >= MIN_USABLE_VIEWPORT_PX &&
        width >= MIN_USABLE_VIEWPORT_PX;
      lastViewportHeight = height;
      lastViewportWidth = width;
      camera.aspect = width / Math.max(height, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      refreshCervicalBoundaryResolution(presentationObjects, width, height);
      refreshCervicalBoundaryResolution(hierarchy.allContent, width, height);
      if (suppressResizeReframes > 0) {
        suppressResizeReframes -= 1;
        if (!becameUsable) {
          const pose = cameraPoseRef.current;
          if (pose?.framed) {
            pose.frameHeight = height;
            pose.frameWidth = width;
          }
          return;
        }
      }
      const pose = cameraPoseRef.current;
      const needsInitialFrame =
        becameUsable ||
        !pose?.framed ||
        (pose.frameHeight ?? 0) < MIN_USABLE_VIEWPORT_PX ||
        (source === "window" && pose.frameKey !== activeFrameKey);
      const significantResize =
        pose?.framed &&
        source === "window" &&
        (Math.abs(height - (pose.frameHeight || 0)) >= 48 ||
          Math.abs(width - (pose.frameWidth || 0)) >= 64);
      // Observer/settle remount noise must not auto-Fit Edit Scans.
      if (framingScan && source !== "window" && !becameUsable) {
        if (pose?.framed) {
          pose.frameHeight = height;
          pose.frameWidth = width;
        }
        return;
      }
      if ((needsInitialFrame || significantResize) && height >= MIN_USABLE_VIEWPORT_PX) {
        frameCaseNow(
          becameUsable
            ? "resize-became-usable"
            : needsInitialFrame
              ? `resize-needs-initial:${source}`
              : "resize-significant-window",
        );
      }
    };
    const onWindowResize = () => handleResize("window");
    window.addEventListener("resize", onWindowResize);
    const resizeObserver =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => handleResize("observer"))
        : null;
    resizeObserver?.observe(container);
    // One more pass after paint — catches late flex layout settlement.
    const settleFrame = window.requestAnimationFrame(() => {
      handleResize("settle");
    });

    return () => {
      cancelAnimationFrame(animationFrame);
      cancelAnimationFrame(settleFrame);
      window.removeEventListener("resize", onWindowResize);
      resizeObserver?.disconnect();
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointermove", handlePointerMove);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      orbitRef.current = null;
      homeBtn?.remove();
      uninstallViewCubeRouting?.();
      viewCube?.dispose?.();
      transformControls.removeEventListener("objectChange", handleGizmoChange);
      transformControls.removeEventListener("dragging-changed", handleDragging);
      transformControls.dispose();
      gizmoRef.current = null;
      sceneRef.current = null;
      rendererRef.current = null;
      fv04MeshesRef.current = [];
      ghostHighlightRef.current = null;
      applyVisualsRef.current = null;
      applyVisibilityRef.current = null;
      environment.dispose();
      disposeObjectTree(hierarchy.allContent);
      disposeObjectTree(presentationObjects);
      renderer.dispose();
      labels.forEach((label) => label.remove());
      recordsRef.current = [];
      archContentRef.current = null;
    };
    // Visibility/wireframe/gizmoMode/selection are applied by dedicated effects so
    // selection changes do not rebuild BufferGeometry + BVH (WP-12 / UX-3).
    // eslint-disable-next-line react-hooks/exhaustive-deps -- sceneGraph/target/original only
  }, [
    sceneGraph,
    targetStage,
    showOriginal,
    scanPrimary,
    scanPrimaryArches?.join(","),
    scanFraming,
    reviewPresentation,
    cameraFrameKey,
    originalOpacity,
    labeledSourceArches,
    gingivaSurfaceMode,
    gingivaDesignProposals,
    scanBaseDesignProposals,
    showCervicalBoundaryCurves,
    experienceMode,
    showViewCube,
    viewCubeMode,
    // surfacePickEnabled intentionally omitted — toggling pick mode must not rebuild/reframe.
  ]);

  // Review boundary overlay: rebuilt on review/edit changes without rebuilding the scene.
  useEffect(() => {
    const parents = archContentRef.current;
    const container = containerRef.current;
    if (!parents || !reviewBoundaryLoops?.length) return;
    const groups = (["upper", "lower"] as const).map((arch) => {
      const group = buildReviewBoundaryGroup(reviewBoundaryLoops, arch);
      parents[arch].add(group);
      if (container) {
        refreshCervicalBoundaryResolution(group, container.clientWidth, container.clientHeight);
      }
      return { arch, group };
    });
    if (container) container.dataset.reviewBoundaryCount = String(reviewBoundaryLoops.length);
    return () => {
      for (const { arch, group } of groups) {
        parents[arch].remove(group);
        disposeObjectTree(group);
      }
      if (container) container.dataset.reviewBoundaryCount = "0";
    };
    // Same rebuild keys as the scene effect above (declared earlier, so it runs first).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    reviewBoundaryLoops,
    sceneGraph,
    targetStage,
    showOriginal,
    scanPrimary,
    scanPrimaryArches?.join(","),
    scanFraming,
    reviewPresentation,
    cameraFrameKey,
    originalOpacity,
    labeledSourceArches,
    showCervicalBoundaryCurves,
    experienceMode,
    showViewCube,
    viewCubeMode,
  ]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const presentation = buildFv04PresentationGroup(fv04Instances);
    const derived = buildFv04DerivedGroup(fv04Instances);
    scene.add(presentation.group);
    scene.add(derived.group);
    fv04MeshesRef.current = [...derived.meshes, ...presentation.meshes];
    return () => {
      scene.remove(presentation.group);
      scene.remove(derived.group);
      disposeObjectTree(presentation.group);
      disposeObjectTree(derived.group);
      fv04MeshesRef.current = [];
    };
  }, [fv04Instances, sceneGeneration]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !showTechnicalOverlays) return;
    const planned: VisualMesh[] = recordsRef.current.map((record) => ({
      id: record.toothKey,
      geometryClass: "PLANNED_MESH",
      visible: record.mesh.visible,
      toothRef: record.tooth.toothRef ?? null,
      fdiNumber: record.tooth.fdiNumber,
      instanceId: record.tooth.instanceId,
    }));
    const derived: VisualMesh[] = fv04Instances.flatMap((instance) =>
      instance.derivedTriangles && instance.visible
        ? [{ id: instance.instanceId, geometryClass: "DERIVED_GEOMETRY", visible: true }]
        : [],
    );
    const decision = visualizeGeometricPairs(
      (stage?.geometricPairs ?? []) as readonly GeometricPairFinding[],
      [...planned, ...derived],
    );
    const group = new THREE.Group();
    group.name = "Fv04GeometricMarks";
    const colors = { proximity: 0xf2c14e, contact: 0x5b8def, collision: 0xe15a4a } as const;
    for (const mark of decision.marks) {
      const record = recordsRef.current.find((item) => item.toothKey === mark.meshId);
      const derivedMesh = fv04MeshesRef.current.find(
        (mesh) =>
          mesh.userData.geometryClass === "DERIVED_GEOMETRY" &&
          mesh.userData.cadInstanceId === mark.meshId,
      );
      const source = record?.mesh ?? derivedMesh;
      if (!source) continue;
      const geometry = source.geometry.clone();
      delete (geometry as { boundsTree?: unknown }).boundsTree;
      const overlay = new THREE.Mesh(
        geometry,
        new THREE.MeshBasicMaterial({
          color: colors[mark.kind],
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
          side: THREE.DoubleSide,
        }),
      );
      overlay.name = `fv04-mark-${mark.kind}-${mark.resultId}-${mark.role}`;
      overlay.raycast = () => undefined;
      overlay.userData = {
        truthState: "COMPUTED",
        claim:
          mark.kind === "collision"
            ? "GEOMETRIC_COLLISION"
            : mark.kind === "contact"
              ? "GEOMETRIC_CONTACT"
              : "GEOMETRIC_PROXIMITY",
        clinical: false,
        occlusion: false,
        resultId: mark.resultId,
        authority: decision.authority,
      };
      group.add(overlay);
    }
    scene.add(group);
    return () => {
      scene.remove(group);
      disposeObjectTree(group);
    };
  }, [stage, fv04Instances, sceneGeneration, showTechnicalOverlays]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !showTechnicalOverlays) return;
    const group = new THREE.Group();
    group.name = "Fv06IprMarks";
    for (const mark of iprContactMarks(iprSites)) {
      const geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(...mark.pointA),
        new THREE.Vector3(...mark.pointB),
      ]);
      const line = new THREE.Line(
        geometry,
        new THREE.LineBasicMaterial({ color: 0xd18b52 }),
      );
      line.name = `fv06-ipr-mark-${mark.siteId}`;
      line.userData = {
        truthState: "COMPUTED",
        iprSource: mark.source,
        clinical: false,
        occlusion: false,
        clinicalPrescription: false,
        authority: "GeometricValidationEngine",
      };
      group.add(line);
    }
    scene.add(group);
    return () => {
      scene.remove(group);
      disposeObjectTree(group);
    };
  }, [iprSites, sceneGeneration, showTechnicalOverlays]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const group = new THREE.Group();
    group.name = "Fv07Attachments";
    const meshes: THREE.Mesh[] = [];
    for (const record of attachmentEditor?.records ?? []) {
      const status = record.setupVersionId === attachmentEditor?.observedSetupVersionId
        ? record.validationStatus
        : "STALE";
      const center = new THREE.Vector3(...record.position).add(
        new THREE.Vector3(...record.surfaceNormal).multiplyScalar(record.shape.depth / 2),
      );
      const geometry = new THREE.BufferGeometry();
      const positions = new Float32Array(record.vertices.length * 3);
      record.vertices.forEach((vertex, index) => {
        positions[index * 3] = vertex[0] - center.x;
        positions[index * 3 + 1] = vertex[1] - center.y;
        positions[index * 3 + 2] = vertex[2] - center.z;
      });
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const indices = new Uint32Array(record.faces.length * 3);
      record.faces.forEach((face, index) => {
        indices[index * 3] = face[0];
        indices[index * 3 + 1] = face[1];
        indices[index * 3 + 2] = face[2];
      });
      geometry.setIndex(new THREE.BufferAttribute(indices, 1));
      geometry.computeVertexNormals();
      const selected = record.lineageId === attachmentEditor?.selectedLineageId;
      const material = new THREE.MeshStandardMaterial({
        color: status === "STALE" ? 0x8d8478 : 0xc4a574,
        roughness: 0.38,
        metalness: 0.08,
        emissive: selected ? 0x8a5a2a : 0x000000,
        emissiveIntensity: selected ? 0.35 : 0,
      });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.copy(center);
      mesh.name = `fv07-attachment-${record.lineageId}`;
      mesh.userData = {
        ...attachmentMeshUserData(record, status),
        restPosition: center.clone(),
        restQuaternion: mesh.quaternion.clone(),
      };
      group.add(mesh);
      meshes.push(mesh);
    }
    attachmentMeshesRef.current = meshes;
    scene.add(group);
    return () => {
      attachmentMeshesRef.current = [];
      scene.remove(group);
      disposeObjectTree(group);
    };
  }, [attachmentEditor, sceneGeneration]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || measureRefusal) return;
    const result = measurePoints(measureHits);
    if (result.status !== "COMPUTED_GEOMETRIC" || measureHits.length < 2) return;
    const positions = measureHits.flatMap((hit) => [...hit.position]);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    const line = new THREE.Line(
      geometry,
      new THREE.LineBasicMaterial({ color: 0xf4e6c8 }),
    );
    line.name = "Fv04Measurement";
    line.userData = {
      truthState: result.truth,
      kind: result.kind,
      clinical: false,
      ipr: false,
      unitLabel: result.unitLabel,
    };
    scene.add(line);
    return () => {
      scene.remove(line);
      disposeObjectTree(line);
    };
  }, [measureHits, measureRefusal, sceneGeneration]);

  useEffect(() => {
    const derivedEligible = fv04MeshesRef.current.filter((mesh) =>
      gizmoAttachAllowed(mesh.userData),
    ).length;
    const plannedEligible = recordsRef.current.filter(
      (record) => gizmoAttachAllowed(record.mesh.userData) && record.tooth.vertices.length > 0,
    ).length;
    const view = sectionView({
      enabled: sectionOn,
      offset: sectionOffset,
      eligibleCount: plannedEligible + derivedEligible,
    });
    const plane = sectionPlaneRef.current;
    const active = view.status === "PRESENTATION_ONLY" && view.normal != null && view.constant != null;
    if (active && view.normal && view.constant != null) {
      plane.normal.set(view.normal[0], view.normal[1], view.normal[2]);
      plane.constant = view.constant;
    }
    const planes = active ? [plane] : [];
    for (const record of recordsRef.current) {
      record.material.clippingPlanes = gizmoAttachAllowed(record.mesh.userData) ? planes : [];
      record.material.needsUpdate = true;
    }
    for (const mesh of fv04MeshesRef.current) {
      const material = mesh.material;
      if (Array.isArray(material)) continue;
      material.clippingPlanes = gizmoAttachAllowed(mesh.userData) ? planes : [];
      material.needsUpdate = true;
    }
  }, [sectionOn, sectionOffset, sceneGeneration]);

  useEffect(() => {
    applyVisibilityRef.current?.();
  }, [
    effectiveShowLower,
    effectiveShowUpper,
    wireframe,
    hiddenToothIds,
    isolatedArch,
    isolatedToothKey,
    verifyPresentationMode,
    reviewPresentation,
  ]);

  // Arch visibility does not change tooth color. Recoloring every labeled scan
  // vertex on Upper/Lower/Both switches made this simple toggle scale with mesh size.
  useEffect(() => {
    applyVisualsRef.current?.();
  }, [isolatedToothKey, wireframe]);

  useEffect(() => {
    if (!presentationLabelsByKey) return;
    for (const record of recordsRef.current) {
      const identity = toothReviewLabel(record.tooth);
      // Honest mode: only show labels present in the map (clinical FDI). Never invent.
      const next = presentationLabelsByKey.get(identity.toothRef) ?? "";
      record.label.textContent = next;
      record.label.title = identity.unresolved
        ? `${identity.toothRef} · Unresolved identity`
        : identity.text;
    }
  }, [presentationLabelsByKey, sceneGeneration]);

  useEffect(() => {
    for (const record of recordsRef.current) {
      const state = toothLabelStates?.get(toothReviewLabel(record.tooth).toothRef);
      if (state) record.label.dataset.labelState = state;
      else delete record.label.dataset.labelState;
      record.label.classList.toggle("is-surface", surfaceLabels);
      if (surfaceLabels || toothLabelStates) record.label.removeAttribute("title");
    }
  }, [toothLabelStates, surfaceLabels, presentationLabelsByKey, sceneGeneration]);

  useEffect(() => {
    const selectedRecord = recordsRef.current.find(({ tooth }) =>
      selectedTooth != null ? toothMatchesKey(tooth, selectedTooth) : false,
    );
    const attachmentMesh = attachmentMeshesRef.current.find(
      (mesh) => mesh.userData.lineageId === attachmentEditor?.selectedLineageId,
    );
    const allowAttachment = attachmentMesh != null && attachmentEditor != null;
    const allowTransform =
      !allowAttachment &&
      transformEnabled &&
      selectedRecord != null &&
      gizmoAttachAllowed(selectedRecord.mesh.userData);
    if (allowAttachment && attachmentMesh) {
      gizmoRef.current?.attach(attachmentMesh);
      if (gizmoRef.current) gizmoRef.current.visible = true;
    } else if (allowTransform && selectedRecord) {
      gizmoRef.current?.attach(selectedRecord.mesh);
      if (gizmoRef.current) gizmoRef.current.visible = true;
    } else {
      gizmoRef.current?.detach();
      if (gizmoRef.current) gizmoRef.current.visible = false;
    }
    gizmoRef.current?.setMode(gizmoMode);
    gizmoRef.current?.setSpace("world");
    if (gizmoRef.current) gizmoRef.current.enabled = allowTransform || allowAttachment;
    applyVisualsRef.current?.();
  }, [gizmoMode, selectedTooth, multiSelectedTeeth, transformEnabled, attachmentEditor]);

  useEffect(() => {
    hoveredKeyRef.current = hoveredToothKey;
    applyVisualsRef.current?.();
  }, [hoveredToothKey]);

  useEffect(() => {
    if (!cameraCommand) return;
    const command = cameraCommand.command;
    if (command.type === "fit-case") {
      fitRef.current?.({ target: "case" });
      onFit();
    } else if (command.type === "fit-arch") {
      fitRef.current?.({ target: "arch", arch: command.arch });
    } else if (command.type === "fit-selection") {
      fitRef.current?.({
        target: "selected",
        selectedKey: command.keys[0] ?? null,
        selectedKeys: command.keys,
      });
    } else if (command.type === "preset") {
      viewRef.current?.(command.preset);
    } else {
      resetRef.current?.();
      onReset();
    }
  }, [cameraCommand, onFit, onReset]);

  function chooseRegion(next: "box" | "lasso"): void {
    setRegionMode((current) => (current === next ? "off" : next));
    setMeasureOn(false);
    regionStartRef.current = null;
    setRegionDrag(null);
    if (orbitRef.current) orbitRef.current.enabled = true;
  }

  return (
    <div
      className="viewport-shell"
      data-testid="viewport-shell"
      data-scan-primary={scanPrimary ? "true" : "false"}
      data-geometry-role={scanPrimary ? "imported-scan" : "review"}
    >
      <div ref={containerRef} className="stage-viewport" data-testid="stage-viewer">
        {regionDrag?.mode === "box" ? (
          <div
            className="region-marquee"
            data-testid="region-marquee"
            style={marqueeStyle(containerRef.current, regionDrag)}
          />
        ) : null}
        {regionDrag?.mode === "lasso" ? (
          <svg
            className="region-marquee"
            data-testid="region-lasso"
            style={{ left: 0, top: 0, width: "100%", height: "100%" }}
          >
            <polyline
              fill="none"
              stroke="#d7e4ff"
              strokeWidth="1"
              points={lassoPoints(containerRef.current, regionDrag.points)}
            />
          </svg>
        ) : null}
      </div>
      {!scanPrimary && experienceMode === "technical" ? (
      <details className="viewport-technical-tools" data-testid="fv04-region-tools" open>
        <summary>Technical tools</summary>
        <div className="viewport-toolbar">
        <button
          className="viewer-tool"
          type="button"
          aria-pressed={regionMode === "box"}
          data-testid="viewport-box-select"
          title="Box select planned teeth. Presentation geometry is excluded."
          onClick={() => chooseRegion("box")}
        >
          Box
        </button>
        <button
          className="viewer-tool"
          type="button"
          aria-pressed={regionMode === "lasso"}
          data-testid="viewport-lasso-select"
          title="Lasso planned teeth. Presentation geometry is excluded."
          onClick={() => chooseRegion("lasso")}
        >
          Lasso
        </button>
        <span className="viewport-hint" data-testid="fv04-region-readout">
          {regionNote}
        </span>
        <button
          className="viewer-tool"
          type="button"
          aria-pressed={sectionOn}
          data-testid="viewport-section"
          title="World-Y cross-section. Not clinical anatomy."
          onClick={() => setSectionOn((current) => !current)}
        >
          Section
        </button>
        {sectionOn ? (
          <input
            aria-label="Section offset"
            data-testid="viewport-section-offset"
            type="range"
            min={-40}
            max={40}
            step={0.5}
            value={sectionOffset}
            onChange={(event) => setSectionOffset(Number(event.target.value))}
          />
        ) : null}
        <span className="viewport-hint" data-testid="fv04-section-readout">
          {sectionReadout(
            sectionView({
              enabled: sectionOn,
              offset: sectionOffset,
              eligibleCount:
                recordsRef.current.filter(
                  (record) =>
                    gizmoAttachAllowed(record.mesh.userData) && record.tooth.vertices.length > 0,
                ).length +
                fv04MeshesRef.current.filter((mesh) => gizmoAttachAllowed(mesh.userData)).length,
            }),
          )}
        </span>
        {measureControlsMountedInDoctorViewport(showBuiltinCameraTools) ? (
          <>
            <button
              className="viewer-tool"
              type="button"
              aria-pressed={measureOn}
              onClick={() => {
                setMeasureOn((current) => !current);
                setMeasureHits([]);
                setMeasureRefusal(null);
              }}
              title="Measure model-space distance or angle. Not IPR."
              data-testid="viewport-measure"
            >
              Measure
            </button>
            <span className="viewport-hint" data-testid="fv04-measurement-readout">
              {measurementReadout(measureOn, measureHits, measureRefusal)}
            </span>
            <span className="viewport-hint" data-testid="fv06-ipr-readout">
              {iprReadout(iprSites, iprFreshness)}
            </span>
            <span className="viewport-hint" data-testid="fv07-attachment-readout">
              {attachmentReadout(attachmentEditor ?? emptyAttachmentEditor(""))}
            </span>
            <span className="viewport-hint" data-testid="fv04-geometric-readout">
              {geometricReadout(stage?.geometricPairs, [
                ...recordsRef.current.map((record) => ({
                  id: record.toothKey,
                  geometryClass: "PLANNED_MESH",
                  visible: record.mesh.visible,
                  toothRef: record.tooth.toothRef ?? null,
                  fdiNumber: record.tooth.fdiNumber,
                  instanceId: record.tooth.instanceId,
                })),
                ...fv04Instances.flatMap((instance) =>
                  instance.derivedTriangles && instance.visible
                    ? [{ id: instance.instanceId, geometryClass: "DERIVED_GEOMETRY", visible: true }]
                    : [],
                ),
              ])}
            </span>
          </>
        ) : null}
        </div>
      </details>
      ) : null}
      {scanPrimary ? null : contextualToolbar}
      {showBuiltinCameraTools ? (
      <div className="viewport-toolbar" aria-label="3D camera controls">
        {CAMERA_PRESETS.map((preset) => (
          <button
            className="viewer-tool"
            key={preset.id}
            onClick={() => viewRef.current?.(preset.id)}
            title={`${preset.label} view`}
            data-testid={`camera-view-${preset.id}`}
          >
            {preset.label}
          </button>
        ))}
        <button
          className="viewer-tool"
          onClick={() => {
            fitRef.current?.({ target: "case" });
            onFit();
          }}
          title="Fit complete case"
          data-testid="camera-fit-case"
        >
          Fit case
        </button>
        <button
          className="viewer-tool"
          onClick={() =>
            fitRef.current?.({
              target: "selected",
              selectedKey: selectedTooth,
            })
          }
          title="Fit selected tooth"
          disabled={!selectedTooth}
          data-testid="camera-fit-selected"
        >
          Fit tooth
        </button>
        <button
          className="viewer-tool"
          onClick={() =>
            fitRef.current?.({
              target: "arch",
              arch: isolatedArch ?? (showUpper && !showLower ? "upper" : "lower"),
            })
          }
          title="Fit selected arch"
          data-testid="camera-fit-arch"
        >
          Fit arch
        </button>
        <button
          className="viewer-tool"
          onClick={() => {
            resetRef.current?.();
            onReset();
          }}
          title="Reset camera"
        >
          Reset
        </button>
        <span className="viewport-hint">Orbit · Pan · Zoom · Click empty to deselect</span>
      </div>
      ) : null}
    </div>
  );
}
