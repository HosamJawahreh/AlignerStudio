/**
 * React host for the persistent Screen 3 `PoseScene` and its tooth-frame gizmo.
 *
 * The renderer, scene, camera, orbit controls, view cube and gizmo are created once per
 * mount. Store changes map onto scene calls: a new session/geometry loads crowns (once per
 * hash), a new staging precomputes matrices, and stage index, selection and preview only
 * update transforms or materials. Clicks select by `tooth_ref` (Shift/Ctrl adds); hover
 * shows the tooth number; a click on the gizmo does not select. Orbiting is paused while
 * the gizmo drags; Esc cancels a drag. The gizmo is shown only while `gizmoMode` is set
 * (the Movement tool). Attachment handles are independent and keep their local tooth-frame
 * pose. Contact, proximity and collision overlays use current geometry evidence; they do not
 * alter enamel or substitute for a doctor-entered IPR proposal.
 */

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { createDoctorViewCube } from "../viewer/doctorViewCube";
import { biteBasisFromArchSamples } from "../viewer/dentalDisplayFrame";
import { installViewCubeRouting } from "../viewer/viewCubeRouting";
import { DOCTOR_VIEW_CUBE_LABELS, viewCubeTargetForDirection } from "../workspace/doctorViewCamera";
import type { DoctorViewId } from "../workspace/DoctorViewPad";
import type { ArchContextGeometry } from "./api";
import { clinicalMessage } from "./clinicalText";
import type { SessionGeometry } from "./geometryCache";
import type { AttachmentTransformMode } from "./demo/demoOverlays";
import { usePlanningState, type PlanningStore } from "./planningStore";
import {
  PoseScene,
  type ClinicalBasis,
  type FindingTint,
  type RendererLike,
  type ViewPreset,
} from "./scene/PoseScene";
import { ToothFrameGizmo, type GizmoMode, type GizmoStatus } from "./scene/ToothFrameGizmo";
import type { Arch, ToothRef } from "./types";
import { useProfessionalSettingsStore } from "../workspace/professionalSettingsStore";

export interface ViewportRenderer extends RendererLike {
  dispose(): void;
  setPixelRatio?(ratio: number): void;
}

export interface ViewRequest {
  preset: ViewPreset;
  nonce: number;
}

export interface Screen3ViewportProps {
  planning: PlanningStore;
  geometry: SessionGeometry | null;
  ghostsVisible?: boolean;
  /** Gizmo handle mode; `null` hides the gizmo. */
  gizmoMode?: GizmoMode | null;
  /** Attachment handle mode; active only while an attachment is selected. */
  attachmentGizmoMode?: AttachmentTransformMode | null;
  attachmentSelectedId?: string | null;
  onAttachmentTransform?: (
    attachmentId: string,
    position: [number, number, number],
    quaternion: [number, number, number, number],
    scale: [number, number, number],
  ) => void;
  context?: Partial<Record<Arch, ArchContextGeometry | null>>;
  basis?: ClinicalBasis | null;
  archVisible?: Record<Arch, boolean>;
  findings?: ReadonlyMap<ToothRef, FindingTint>;
  viewRequest?: ViewRequest | null;
  /** Called when the view cube or Home applies a preset. */
  onViewChange?: (preset: ViewPreset) => void;
  /** Visible tooth label (FDI number) by `tooth_ref`, for hover. */
  labels?: ReadonlyMap<ToothRef, string>;
  /** Show persistent on-tooth FDI badges, when the caller provides a toggle. */
  showToothNumbers?: boolean;
  onToggleToothNumbers?: () => void;
  /** Larger model framing for the isolated demo. Clinical Screen 3 leaves this unset. */
  fitFill?: number;
  /** Demo gingiva. Clinical Screen 3 leaves this unset and keeps the verify material. */
  gingivaPresentation?: "standard" | "verify";
  /** Frame the visible arch only. Clinical Screen 3 leaves this unset. */
  fitVisibleOnly?: boolean;
  /** Soft contact disc. Clinical Screen 3 leaves this unset. */
  contactShadow?: boolean;
  /** Calmer enamel and gingiva response. Clinical Screen 3 leaves this unset. */
  calmFinish?: boolean;
  /** Transform-handle size. Clinical Screen 3 leaves this unset (0.72). */
  gizmoSize?: number;
  /** Demo-only stage glide, in milliseconds. Clinical Screen 3 leaves this unset. */
  stageGlideMs?: number;
  /** Build tooth pick trees after the first frame so the treatment plan appears sooner. */
  deferBvh?: boolean;
  createRenderer?: (canvas: HTMLCanvasElement) => ViewportRenderer;
  createGizmoControls?: (camera: THREE.Camera, domElement: HTMLElement) => TransformControls;
  onSceneReady?: (scene: PoseScene | null) => void;
  onGizmoReady?: (gizmo: ToothFrameGizmo | null) => void;
  onAttachmentPick?: (attachmentId: string | null) => void;
  className?: string;
}

const CLICK_SLOP_PX = 4;
const GIZMO_SIZE = 0.72;
const NO_FINDINGS: ReadonlyMap<ToothRef, FindingTint> = new Map();
const NO_LABELS: ReadonlyMap<ToothRef, string> = new Map();

/** View-cube elements with a validated doctor view, as Screen 3 presets. */
const CUBE_PRESETS: Record<DoctorViewId, ViewPreset> = {
  front: "front",
  three_quarter: "home",
  upper: "upper",
  lower: "lower",
};

/** Verify Teeth's renderer settings (StageViewer), so enamel and gingiva read the same. */
function createWebGlRenderer(canvas: HTMLCanvasElement): ViewportRenderer {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  return renderer;
}

/** The studio reflection map StageViewer uses; WebGL renderers only (tests inject fakes). */
function installStudioEnvironment(renderer: ViewportRenderer, scene: THREE.Scene): () => void {
  if (!(renderer instanceof THREE.WebGLRenderer)) return () => undefined;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const environment = pmrem.fromScene(new RoomEnvironment(), 0.18).texture;
  pmrem.dispose();
  scene.environment = environment;
  scene.environmentIntensity = 0.4;
  return () => {
    scene.environment = null;
    environment.dispose();
  };
}

export function Screen3Viewport({
  planning,
  geometry,
  ghostsVisible = false,
  gizmoMode = "translate",
  attachmentGizmoMode = null,
  attachmentSelectedId = null,
  onAttachmentTransform,
  context,
  basis = null,
  archVisible,
  findings = NO_FINDINGS,
  viewRequest = null,
  onViewChange,
  labels,
  showToothNumbers = false,
  onToggleToothNumbers,
  fitFill,
  gingivaPresentation,
  fitVisibleOnly = false,
  contactShadow = false,
  calmFinish = false,
  gizmoSize = GIZMO_SIZE,
  stageGlideMs = 0,
  deferBvh = false,
  createRenderer = createWebGlRenderer,
  createGizmoControls,
  onSceneReady,
  onGizmoReady,
  onAttachmentPick,
  className,
}: Screen3ViewportProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<PoseScene | null>(null);
  const rendererRef = useRef<ViewportRenderer | null>(null);
  const gizmoRef = useRef<ToothFrameGizmo | null>(null);
  const attachmentControlsRef = useRef<TransformControls | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const readyRef = useRef(onSceneReady);
  readyRef.current = onSceneReady;
  const gizmoReadyRef = useRef(onGizmoReady);
  gizmoReadyRef.current = onGizmoReady;
  const viewChangeRef = useRef(onViewChange);
  viewChangeRef.current = onViewChange;
  const gizmoControlsRef = useRef(createGizmoControls);
  gizmoControlsRef.current = createGizmoControls;
  const attachmentTransformRef = useRef(onAttachmentTransform);
  attachmentTransformRef.current = onAttachmentTransform;
  const attachmentPickRef = useRef(onAttachmentPick);
  attachmentPickRef.current = onAttachmentPick;
  const [sceneError, setSceneError] = useState<string | null>(null);
  const [gizmoState, setGizmoState] = useState<{ status: GizmoStatus; reason: string | null }>({
    status: "hidden",
    reason: null,
  });
  const [hover, setHover] = useState<{ ref: ToothRef; x: number; y: number } | null>(null);
  const plan = usePlanningState(planning, (state) => state.plan);
  const staging = usePlanningState(planning, (state) => state.staging);
  const stageIndex = usePlanningState(planning, (state) => state.stageIndex);
  const selection = usePlanningState(planning, (state) => state.selection);
  const preview = usePlanningState(planning, (state) => state.preview);
  const viewerBackground = useProfessionalSettingsStore((state) => state.background);
  const labelSetting = useProfessionalSettingsStore((state) => state.labels);
  const showGrid = useProfessionalSettingsStore((state) => state.showGrid);
  const showAxes = useProfessionalSettingsStore((state) => state.showAxes);
  const showViewCube = useProfessionalSettingsStore((state) => state.showViewCube);
  const wireframe = useProfessionalSettingsStore((state) => state.wireframe);
  const selectionHighlight = useProfessionalSettingsStore((state) => state.selectionOutline);
  const orbitSensitivity = useProfessionalSettingsStore((state) => state.orbitSensitivity);
  const renderQuality = useProfessionalSettingsStore((state) => state.renderQuality);
  const viewerSettingsRef = useRef({
    viewerBackground,
    wireframe,
    selectionHighlight,
    orbitSensitivity,
    renderQuality,
  });
  viewerSettingsRef.current = {
    viewerBackground,
    wireframe,
    selectionHighlight,
    orbitSensitivity,
    renderQuality,
  };

  const syncControls = () => {
    const scene = sceneRef.current;
    const controls = controlsRef.current;
    const target = scene?.camera.userData.target as number[] | undefined;
    if (!controls || !target) return;
    controls.target.fromArray(target);
    controls.update();
  };

  const showPreset = (preset: ViewPreset) => {
    sceneRef.current?.viewPreset(preset);
    syncControls();
    viewChangeRef.current?.(preset);
  };

  useEffect(() => {
    const host = hostRef.current;
    host?.classList.toggle("is-settings-grid", showGrid);
    host?.classList.toggle("is-settings-axes", showAxes);
    host?.classList.toggle("is-settings-no-viewcube", !showViewCube);
    if (sceneRef.current) {
      const color = {
        navy: 0x0d1522,
        charcoal: 0x17191d,
        slate: 0x24303d,
        light: 0xdfe4e8,
      }[viewerBackground];
      sceneRef.current.scene.background = new THREE.Color(color);
      sceneRef.current.setWireframe(wireframe);
      sceneRef.current.setSelectionHighlight(selectionHighlight);
      sceneRef.current.requestRender();
    }
    rendererRef.current?.setPixelRatio?.(
      Math.min(
        window.devicePixelRatio || 1,
        renderQuality === "high" ? 2 : renderQuality === "performance" ? 1 : 1.5,
      ),
    );
    if (controlsRef.current) {
      controlsRef.current.rotateSpeed =
        orbitSensitivity === "slow" ? 0.55 : orbitSensitivity === "fast" ? 1.35 : 0.85;
    }
  }, [
    orbitSensitivity,
    renderQuality,
    selectionHighlight,
    showAxes,
    showGrid,
    showViewCube,
    viewerBackground,
    wireframe,
  ]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.display = "block";
    host.appendChild(canvas);
    const settings = viewerSettingsRef.current;
    const renderer = createRenderer(canvas);
    renderer.setPixelRatio?.(
      Math.min(
        window.devicePixelRatio || 1,
        settings.renderQuality === "high" ? 2 : settings.renderQuality === "performance" ? 1 : 1.5,
      ),
    );
    const scene = new PoseScene({
      renderer,
      fitFill,
      gingivaPresentation,
      fitVisibleOnly,
      contactShadow,
      calmFinish,
      deferBvh,
    });
    const background = {
      navy: 0x0d1522,
      charcoal: 0x17191d,
      slate: 0x24303d,
      light: 0xdfe4e8,
    }[settings.viewerBackground];
    scene.scene.background = new THREE.Color(background);
    scene.setWireframe(settings.wireframe);
    scene.setSelectionHighlight(settings.selectionHighlight);
    const disposeEnvironment = installStudioEnvironment(renderer, scene.scene);
    if (calmFinish) scene.scene.environmentIntensity = 0.26;
    const controls = new OrbitControls(scene.camera, canvas);
    controls.enableDamping = false;
    controls.rotateSpeed =
      settings.orbitSensitivity === "slow"
        ? 0.55
        : settings.orbitSensitivity === "fast"
          ? 1.35
          : 0.85;
    const onControls = () => scene.requestRender();
    controls.addEventListener("change", onControls);

    const cube =
      renderer instanceof THREE.WebGLRenderer
        ? createDoctorViewCube(scene.camera, renderer, host, DOCTOR_VIEW_CUBE_LABELS)
        : null;
    let uninstallRouting: () => void = () => undefined;
    const cubeElement = host.querySelector<HTMLElement>(".cad-viewport-gizmo");
    if (cube) {
      cube.attachControls(controls);
      cube.addEventListener("change", onControls);
      scene.setOverlayRender(() => cube.render());
      cubeElement?.addEventListener("pointermove", onControls);
      cubeElement?.addEventListener("pointerleave", onControls);
      uninstallRouting = installViewCubeRouting(cube, (direction) => {
        const length = Math.hypot(direction[0], direction[1], direction[2]) || 1;
        const nx = direction[0] / length;
        const ny = direction[1] / length;
        const nz = direction[2] / length;
        // Lateral faces are real Screen 3 presets. The shared doctor-view map only
        // names front, upper, lower and three-quarter, so left and right fell through.
        const preset: ViewPreset | null =
          ny < -0.9 ? "upper" : ny > 0.9 ? "lower" : nz > 0.9 ? "front" : nx > 0.9 ? "left" : nx < -0.9 ? "right" : null;
        const target = preset ? null : viewCubeTargetForDirection(direction);
        const resolved = preset ?? (target ? CUBE_PRESETS[target] : null);
        if (!resolved) return false;
        scene.viewPreset(resolved);
        controls.target.fromArray(scene.camera.userData.target as number[]);
        controls.update();
        viewChangeRef.current?.(resolved);
        return true;
      });
    }

    const gizmo = new ToothFrameGizmo({
      scene,
      planning,
      domElement: canvas,
      createControls: gizmoControlsRef.current,
    });
    (gizmo.controls as Partial<TransformControls>).setSize?.(gizmoSize);
    const attachmentControls = gizmoControlsRef.current
      ? gizmoControlsRef.current(scene.camera, canvas)
      : new TransformControls(scene.camera, canvas);
    attachmentControls.setSpace("local");
    attachmentControls.setMode("translate");
    attachmentControls.setSize(gizmoSize * 0.92);
    attachmentControls.enabled = false;
    scene.scene.add(attachmentControls);
    const onDragging = (event: { value: unknown }) => {
      controls.enabled = !event.value;
    };
    const onAttachmentDragging = (event: { value: unknown }) => {
      controls.enabled = !event.value;
    };
    const onAttachmentMouseUp = () => {
      const object = attachmentControls.object;
      const id = String(object?.userData.attachmentId ?? "");
      if (!id || !(object instanceof THREE.Mesh)) return;
      attachmentTransformRef.current?.(
        id,
        [object.position.x, object.position.y, object.position.z],
        [object.quaternion.x, object.quaternion.y, object.quaternion.z, object.quaternion.w],
        [
          Math.max(0.25, Math.min(4, object.scale.x)),
          Math.max(0.25, Math.min(4, object.scale.y)),
          Math.max(0.25, Math.min(4, object.scale.z)),
        ],
      );
    };
    gizmo.controls.addEventListener("dragging-changed", onDragging);
    attachmentControls.addEventListener("dragging-changed", onAttachmentDragging);
    attachmentControls.addEventListener("change", onControls);
    attachmentControls.addEventListener("mouseUp", onAttachmentMouseUp);
    const stopStatus = gizmo.onStatusChange((g) =>
      setGizmoState({ status: g.status, reason: g.reason }),
    );
    setGizmoState({ status: gizmo.status, reason: gizmo.reason });
    let down: { x: number; y: number } | null = null;
    let hoverFrame = 0;
    let lastMove: PointerEvent | null = null;
    const ndc = (event: PointerEvent): [number, number] | null => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      return [
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      ];
    };
    const onPointerDown = (event: PointerEvent) => {
      const attachmentEngaged =
        attachmentControls.enabled &&
        (attachmentControls.dragging || attachmentControls.axis !== null);
      down = gizmo.engaged || attachmentEngaged ? null : { x: event.clientX, y: event.clientY };
    };
    const onPointerUp = (event: PointerEvent) => {
      const start = down;
      down = null;
      if (!start || Math.hypot(event.clientX - start.x, event.clientY - start.y) > CLICK_SLOP_PX)
        return;
      const point = ndc(event);
      if (!point) return;
      const attachmentId = scene.pickAttachment(point[0], point[1]);
      if (attachmentId) {
        attachmentPickRef.current?.(attachmentId);
        return;
      }
      attachmentPickRef.current?.(null);
      const ref = scene.pick(point[0], point[1]);
      const additive = event.shiftKey || event.ctrlKey || event.metaKey;
      if (ref) planning.select(ref, additive ? "toggle" : "replace");
      else if (!additive) planning.clearSelection();
    };
    const updateHover = () => {
      hoverFrame = 0;
      const event = lastMove;
      const attachmentEngaged =
        attachmentControls.enabled &&
        (attachmentControls.dragging || attachmentControls.axis !== null);
      if (!event || event.buttons !== 0 || gizmo.engaged || attachmentEngaged) {
        scene.setHover(null);
        setHover(null);
        return;
      }
      const point = ndc(event);
      const ref = point ? scene.pick(point[0], point[1]) : null;
      scene.setHover(ref);
      const rect = canvas.getBoundingClientRect();
      setHover(ref ? { ref, x: event.clientX - rect.left, y: event.clientY - rect.top } : null);
    };
    const onPointerMove = (event: PointerEvent) => {
      lastMove = event;
      if (!hoverFrame) hoverFrame = requestAnimationFrame(updateHover);
    };
    const onPointerLeave = () => {
      lastMove = null;
      scene.setHover(null);
      setHover(null);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") gizmo.cancel();
    };
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerleave", onPointerLeave);
    window.addEventListener("keydown", onKeyDown);
    const resize = () => {
      scene.resize(host.clientWidth, host.clientHeight);
      cube?.update(false);
    };
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
    observer?.observe(host);
    resize();
    sceneRef.current = scene;
    rendererRef.current = renderer;
    gizmoRef.current = gizmo;
    attachmentControlsRef.current = attachmentControls;
    controlsRef.current = controls;
    readyRef.current?.(scene);
    gizmoReadyRef.current?.(gizmo);
    return () => {
      if (hoverFrame) cancelAnimationFrame(hoverFrame);
      observer?.disconnect();
      window.removeEventListener("keydown", onKeyDown);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      controls.removeEventListener("change", onControls);
      gizmo.controls.removeEventListener("dragging-changed", onDragging);
      attachmentControls.removeEventListener("dragging-changed", onAttachmentDragging);
      attachmentControls.removeEventListener("change", onControls);
      attachmentControls.removeEventListener("mouseUp", onAttachmentMouseUp);
      stopStatus();
      gizmo.dispose();
      attachmentControls.detach();
      attachmentControls.dispose();
      if (cube) {
        uninstallRouting();
        cubeElement?.removeEventListener("pointermove", onControls);
        cubeElement?.removeEventListener("pointerleave", onControls);
        cube.removeEventListener("change", onControls);
        scene.setOverlayRender(null);
        cube.dispose();
      }
      controls.dispose();
      disposeEnvironment();
      scene.dispose();
      renderer.dispose();
      canvas.remove();
      sceneRef.current = null;
      gizmoRef.current = null;
      attachmentControlsRef.current = null;
      controlsRef.current = null;
      rendererRef.current = null;
      readyRef.current?.(null);
      gizmoReadyRef.current?.(null);
    };
  }, [
    createRenderer,
    planning,
    fitFill,
    gingivaPresentation,
    fitVisibleOnly,
    contactShadow,
    calmFinish,
    gizmoSize,
    deferBvh,
  ]);

  useEffect(() => {
    const gizmo = gizmoRef.current;
    if (!gizmo) return;
    gizmo.setEnabled(gizmoMode !== null);
    if (gizmoMode) gizmo.setMode(gizmoMode);
  }, [gizmoMode]);

  useEffect(() => {
    const controls = attachmentControlsRef.current;
    const scene = sceneRef.current;
    if (!controls || !scene) return;
    if (!attachmentGizmoMode || !attachmentSelectedId) {
      controls.detach();
      controls.enabled = false;
      scene.requestRender();
      return;
    }
    controls.setMode(attachmentGizmoMode);
    controls.enabled = true;
    const frame = requestAnimationFrame(() => {
      let selected: THREE.Mesh | null = null;
      scene.scene.traverse((object) => {
        if (
          !selected &&
          object.userData.attachmentId === attachmentSelectedId &&
          (object as THREE.Mesh).isMesh
        ) {
          selected = object as THREE.Mesh;
        }
      });
      if (!selected || sceneRef.current !== scene) {
        controls.detach();
        scene.requestRender();
        return;
      }
      scene.scene.updateMatrixWorld(true);
      controls.attach(selected);
      scene.requestRender();
    });
    return () => cancelAnimationFrame(frame);
  }, [attachmentGizmoMode, attachmentSelectedId, plan, geometry, staging, stageIndex]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !plan || !geometry || geometry.sessionId !== plan.session_id) return;
    try {
      const fresh = scene.loadedSessionId !== plan.session_id;
      scene.load({ sessionId: plan.session_id, teeth: plan.teeth, crowns: geometry.crowns });
      if (fresh) syncControls();
      setSceneError(null);
    } catch (error) {
      setSceneError(error instanceof Error ? error.message : String(error));
    }
  }, [plan, geometry]);

  useEffect(() => {
    sceneRef.current?.setToothLabels(labels ?? NO_LABELS, showToothNumbers);
  }, [labels, showToothNumbers, plan, geometry]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    // The scan stores the occlusal plane in XY. A pitch-plus-yaw Euler leaves Front
    // looking across the chewing surfaces. Map the anatomical axes onto the camera
    // frame instead, and do not rotate the stored tooth vertices.
    scene.setDentalDisplayFrame(null);
    const crowns = geometry?.crowns;
    const upper: [number, number, number][] = [];
    const lower: [number, number, number][] = [];
    const incisors: [number, number, number][] = [];
    if (crowns && plan) {
      for (const tooth of plan.teeth) {
        const crown = crowns.get(tooth.tooth_ref);
        if (!crown) continue;
        const bucket = tooth.arch === "upper" ? upper : lower;
        const unit = tooth.accepted_fdi == null ? 0 : tooth.accepted_fdi % 10;
        const positions = crown.positions;
        const step = Math.max(3, Math.floor(positions.length / 240) * 3);
        for (let index = 0; index + 2 < positions.length; index += step) {
          const sample: [number, number, number] = [positions[index]!, positions[index + 1]!, positions[index + 2]!];
          bucket.push(sample);
          if (unit === 1 || unit === 2) incisors.push(sample);
        }
      }
    }
    const bite = biteBasisFromArchSamples(upper, lower, incisors);
    scene.setClinicalBasis(
      bite ? { superior: [...bite.superior], anterior: [...bite.anterior] } : null,
    );
    const host = hostRef.current;
    if (host) {
      scene.hierarchy.allContent.updateMatrixWorld(true);
      const size = new THREE.Box3().setFromObject(scene.hierarchy.allContent).getSize(new THREE.Vector3());
      host.dataset.worldSpan = `${size.x.toFixed(1)} ${size.y.toFixed(1)} ${size.z.toFixed(1)}`;
    }
    syncControls();
  }, [basis, geometry, plan]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    for (const arch of ["upper", "lower"] as const) {
      scene.setArchContext(arch, context?.[arch] ?? null);
    }
    // Presentation-only cervical teeth are not independent scene authorities.
    // The verified crown snapshot is the one tooth mesh moved and staged by PoseScene.
    scene.clearSolidToothDisplays();
    const host = hostRef.current;
    if (host) {
      scene.hierarchy.allContent.updateMatrixWorld(true);
      const size = new THREE.Box3().setFromObject(scene.hierarchy.allContent).getSize(new THREE.Vector3());
      host.dataset.worldSpan = `${size.x.toFixed(1)} ${size.y.toFixed(1)} ${size.z.toFixed(1)}`;
    }
    syncControls();
  }, [context, geometry]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !archVisible) return;
    scene.setArchVisible("upper", archVisible.upper);
    scene.setArchVisible("lower", archVisible.lower);
  }, [archVisible, plan, geometry]);

  useEffect(() => {
    if (!viewRequest) return;
    sceneRef.current?.viewPreset(viewRequest.preset);
    syncControls();
  }, [viewRequest]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !staging || scene.loadedSessionId !== staging.session_id) return;
    try {
      scene.setStaging(staging);
    } catch (error) {
      setSceneError(error instanceof Error ? error.message : String(error));
    }
  }, [staging, plan, geometry]);

  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    if (stageGlideMs > 0) scene.glideStage(stageIndex, stageGlideMs);
    else scene.setStage(stageIndex);
  }, [stageIndex, staging, plan, geometry, stageGlideMs]);

  useEffect(() => {
    sceneRef.current?.setSelection(selection);
  }, [selection, plan, geometry]);

  useEffect(() => {
    sceneRef.current?.setFindings(findings);
  }, [findings, plan, geometry]);

  useEffect(() => {
    sceneRef.current?.setGhostsVisible(ghostsVisible);
  }, [ghostsVisible, plan, geometry]);

  const shownPreview = useRef(new Set<string>());
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    for (const ref of shownPreview.current) {
      if (!(ref in preview)) scene.setPreviewPose(ref, null);
    }
    for (const [ref, pose] of Object.entries(preview)) scene.setPreviewPose(ref, pose);
    shownPreview.current = new Set(Object.keys(preview));
  }, [preview, staging, plan, geometry]);

  const last = staging ? staging.stage_count - 1 : 0;
  const single = selection.length === 1;
  const reason = gizmoState.reason;
  let gizmoNote: JSX.Element | null = null;
  if (gizmoMode && single && reason === "gizmo_edits_target_stage") {
    gizmoNote = (
      <>
        Teeth are moved at the target stage.{" "}
        <button
          type="button"
          className="text-button"
          data-testid="screen3-gizmo-go-target"
          onClick={() => planning.setStageIndex(last)}
        >
          Go to target
        </button>
      </>
    );
  } else if (gizmoMode && single && gizmoState.status === "disabled" && reason) {
    gizmoNote = <>{clinicalMessage(reason)}</>;
  }
  return (
    <div
      ref={hostRef}
      className={[
        "s3-viewport",
        showGrid ? "is-settings-grid" : "",
        showAxes ? "is-settings-axes" : "",
        showViewCube ? "" : "is-settings-no-viewcube",
        className ?? "",
      ]
        .filter(Boolean)
        .join(" ")}
      data-testid="screen3-viewport"
    >
      <div
        className="s3-gizmo-status"
        data-testid="screen3-gizmo-toolbar"
        data-mode={gizmoMode ?? "off"}
        data-status={gizmoState.status}
        data-reason={reason ?? ""}
        hidden={!gizmoNote}
      >
        {gizmoNote ? (
          <span className="s3-gizmo-note" role="status" data-testid="screen3-gizmo-reason">
            {gizmoNote}
          </span>
        ) : null}
      </div>
      {onToggleToothNumbers ? (
        <button
          type="button"
          className="s3-tooth-number-toggle"
          data-testid="screen3-fdi-label-toggle"
          aria-label={showToothNumbers ? "Hide FDI labels on teeth" : "Show FDI labels on teeth"}
          aria-pressed={showToothNumbers}
          title={showToothNumbers ? "Hide FDI labels on teeth" : "Show FDI labels on teeth"}
          onClick={onToggleToothNumbers}
        >
          FDI labels
        </button>
      ) : null}
      <button
        type="button"
        className="cad-view-home-btn"
        data-testid="view-cube-home"
        aria-label="Home view"
        onClick={() => showPreset("home")}
      >
        Home
      </button>
      {hover &&
      labelSetting !== "off" &&
      (labelSetting === "all" || selection.includes(hover.ref)) ? (
        <div
          className="s3-hover-label"
          data-testid="screen3-hover-label"
          style={{ left: hover.x + 14, top: hover.y + 10 }}
        >
          {labels?.get(hover.ref) ?? ""}
        </div>
      ) : null}
      {sceneError ? (
        <div
          className="s3-viewport-error"
          role="alert"
          data-testid="screen3-viewport-error"
          data-code={sceneError}
        >
          The 3D view could not be built for this plan.
        </div>
      ) : null}
    </div>
  );
}
