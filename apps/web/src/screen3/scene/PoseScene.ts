/**
 * Persistent three.js scene for Screen 3 (its own viewport; `StageViewer` is not used).
 *
 * - One `BufferGeometry` per crown hash, built once from the verified cache arrays in
 *   case space S. The arrays are shared, never copied or written; the BVH is built once
 *   per geometry in indirect mode so the index buffer is never reordered.
 * - One mesh per tooth with `matrixAutoUpdate = false`. A pose is applied only through
 *   `mesh.matrix = rigidPose.poseMatrix(pivot, q, t)`; vertices are never rewritten.
 * - All stage matrices are computed once per staging. A stage change copies 16 numbers
 *   per tooth into `mesh.matrix` and requests a render: no geometry, material, mesh,
 *   renderer or network work.
 * - The target ghost shares the tooth geometry; toggling it flips `visible` only.
 * - Selection, hover and picking are keyed by `tooth_ref` only.
 */

import * as THREE from "three";
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from "three-mesh-bvh";
import { DataProvenance } from "@alignerstudio/contracts";
import { createEnamelMaterial, preparedBaseGingivaProfile } from "../../viewer/materialProfiles";
import { installDentalStudioLighting } from "../../viewer/presentation/lighting";
import {
  cameraPositionForBounds,
  computeObjectBounds,
  framingViewportMetrics,
  MODEL_PRESENTATION_SCALE,
  PRESENTATION_FIT_FILL,
} from "../../viewer/workspace/fitTargets";
import { pickToothFromPointer } from "../../viewer/workspace/picking";
import { poseGingiva, type GingivaWeight } from "../presentation/acceptedLook";
import {
  createCaseSceneHierarchy,
  setArchGroupVisibility,
  type CaseSceneHierarchy,
} from "../../viewer/workspace/sceneHierarchy";
import { toothVisualStyle, type ToothVisualStyle } from "../../viewer/workspace/selectionVisuals";
import { experimentalDisplayCapFor } from "../crownTopology";
import { fdiBadgeText } from "../clinicalText";
import type { CrownGeometry } from "../geometryCache";
import { poseMatrix, type Mat4, type Quat, type Vec3 } from "../rigidPose";
import type { Arch, StagingDocument, ToothRef, ToothRole, ToothView } from "../types";

export class PoseSceneError extends Error {
  readonly code: string;
  readonly detail: Record<string, unknown>;

  constructor(code: string, detail: Record<string, unknown> = {}) {
    super(code);
    this.name = "PoseSceneError";
    this.code = code;
    this.detail = detail;
  }
}

export interface RendererLike {
  render(scene: THREE.Scene, camera: THREE.Camera): void;
  setSize(width: number, height: number, updateStyle?: boolean): void;
}

export type GingivaResponseStatus =
  "BLOCKED_UNAVAILABLE" | "STATIC_PRESENTATION_ONLY" | "BLOCKED_UNSUPPORTED";

export type SceneTooth = Pick<
  ToothView,
  "tooth_ref" | "arch" | "role" | "requires_review" | "crown_binding_sha256" | "pose"
>;

export interface PoseSceneLoadInput {
  sessionId: string;
  teeth: readonly SceneTooth[];
  crowns: ReadonlyMap<ToothRef, CrownGeometry>;
}

export interface PoseSceneOptions {
  renderer?: RendererLike | null;
  requestFrame?: (callback: () => void) => number;
  /** Fraction of the view the model fills. Omitted keeps the clinical Screen 3 framing. */
  fitFill?: number;
  /** Gingiva material. Omitted keeps the clinical Screen 3 verify gingiva. */
  gingivaPresentation?: "standard" | "verify";
  /** Frame only what is currently visible. Clinical Screen 3 leaves this unset. */
  fitVisibleOnly?: boolean;
  /** Soft disc under the model. Clinical Screen 3 leaves this unset. */
  contactShadow?: boolean;
  /** Calmer enamel response. Clinical Screen 3 leaves this unset. */
  calmFinish?: boolean;
  /** Build pick acceleration after the first frame. Clinical Screen 3 leaves this unset. */
  deferBvh?: boolean;
}

export interface PoseSceneStats {
  geometriesBuilt: number;
  bvhBuilt: number;
  materialsCreated: number;
  meshesCreated: number;
  stagingsApplied: number;
  stageChanges: number;
  renderRequests: number;
  renders: number;
}

export interface ToothAppearanceInput {
  arch: Arch;
  role: ToothRole;
  requiresReview: boolean;
  selected: boolean;
  primary: boolean;
  hovered: boolean;
}

export interface ToothAppearance extends ToothVisualStyle {
  depthWrite: boolean;
}

/** Validation finding shown on a tooth: plan-generated or already in the accepted scan. */
export interface FindingTint {
  kind: "collision" | "contact";
  origin: "plan" | "source";
}

/** Clinical arch axes in case space S (from the frozen Stage 0 arch frame). */
export interface ClinicalBasis {
  superior: readonly number[];
  anterior: readonly number[];
}

export type ViewPreset = "home" | "front" | "upper" | "lower" | "left" | "right";

/**
 * View directions in the clinically oriented world: +Y superior, +Z anterior, patient
 * right towards −X (the viewer faces the patient). Occlusal views keep anterior up.
 */
const VIEW_DIRECTIONS: Record<ViewPreset, [number, number, number]> = {
  home: [0, 0.32, 1],
  front: [0, 0.2, 1],
  upper: [0, -1, 0.02],
  lower: [0, 1, 0.02],
  left: [1, 0.05, 0],
  right: [-1, 0.05, 0],
};

const COLLISION_COLOR = 0xe98780;
const CONTACT_COLOR = 0xd7a94f;

const PASSIVE_TINT = new THREE.Color(0xd9d5cd);
const LOCKED_TINT = new THREE.Color(0x8fa3b8);
const EXCLUDED_COLOR = 0xb9b4ab;
const GHOST_COLOR = 0x7fb4d8;
const scratchColor = new THREE.Color();

/**
 * Role-aware tooth look on top of the shared selection visuals. PASSIVE is muted,
 * LOCKED (including frame-review locks) is blue-grey, EXCLUDED is translucent context.
 */
export function toothAppearance(input: ToothAppearanceInput): ToothAppearance {
  const style = toothVisualStyle({
    arch: input.arch,
    selected: input.selected && input.primary,
    multiSelected: input.selected && !input.primary,
    hovered: input.hovered,
    presentation: "verify",
  });
  const out: ToothAppearance = { ...style, depthWrite: true };
  if (input.role === "EXCLUDED") {
    out.color = input.selected ? style.color : EXCLUDED_COLOR;
    out.opacity = 0.35;
    out.transparent = true;
    out.depthWrite = false;
    return out;
  }
  if (input.selected) return out;
  if (input.role === "LOCKED" || input.requiresReview) {
    out.color = scratchColor.setHex(style.color).lerp(LOCKED_TINT, 0.45).getHex();
  } else if (input.role === "PASSIVE") {
    out.color = scratchColor.setHex(style.color).lerp(PASSIVE_TINT, 0.2).getHex();
  }
  return out;
}

interface ToothNode {
  ref: ToothRef;
  arch: Arch;
  role: ToothRole;
  requiresReview: boolean;
  hash: string;
  pivot: Vec3;
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  ghost: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  displayCap: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial> | null;
  ghostDisplayCap: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial> | null;
  toothNumberLabel: THREE.Sprite | null;
  toothNumberLabelText: string | null;
  slot: number;
  preview: boolean;
}

type BvhGeometry = THREE.BufferGeometry & { boundsTree?: unknown };

interface ToothLabelAnchorScratch {
  raycaster: THREE.Raycaster;
  localCenter: THREE.Vector3;
  worldCenter: THREE.Vector3;
  cameraPosition: THREE.Vector3;
  direction: THREE.Vector3;
  hitPoint: THREE.Vector3;
  localAnchor: THREE.Vector3;
  intersections: THREE.Intersection[];
}

function createToothLabelAnchorScratch(): ToothLabelAnchorScratch {
  const raycaster = new THREE.Raycaster();
  // BVH nearest-hit traversal avoids collecting and sorting every crown intersection.
  (raycaster as THREE.Raycaster & { firstHitOnly: boolean }).firstHitOnly = true;
  return {
    raycaster,
    localCenter: new THREE.Vector3(),
    worldCenter: new THREE.Vector3(),
    cameraPosition: new THREE.Vector3(),
    direction: new THREE.Vector3(),
    hitPoint: new THREE.Vector3(),
    localAnchor: new THREE.Vector3(),
    intersections: [],
  };
}

function toothLabelSurfaceAnchor(
  mesh: THREE.Mesh,
  camera: THREE.Camera,
  scratch: ToothLabelAnchorScratch,
): THREE.Vector3 | null {
  const geometry = mesh.geometry;
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const bounds = geometry.boundingBox;
  if (!bounds) return null;

  mesh.updateWorldMatrix(true, false);
  camera.updateWorldMatrix(true, false);
  bounds.getCenter(scratch.localCenter);
  scratch.worldCenter.copy(scratch.localCenter);
  mesh.localToWorld(scratch.worldCenter);
  camera.getWorldPosition(scratch.cameraPosition);
  scratch.direction.subVectors(scratch.worldCenter, scratch.cameraPosition);
  if (scratch.direction.lengthSq() < 1e-12) return null;
  scratch.direction.normalize();
  scratch.raycaster.set(scratch.cameraPosition, scratch.direction);
  scratch.intersections.length = 0;
  scratch.raycaster.intersectObject(mesh, false, scratch.intersections);
  const surface = scratch.intersections[0];
  if (!surface) return null;

  scratch.hitPoint.copy(surface.point).addScaledVector(scratch.direction, -0.08);
  return mesh.worldToLocal(scratch.localAnchor.copy(scratch.hitPoint));
}

function fastToothLabelAnchor(
  mesh: THREE.Mesh,
  camera: THREE.Camera,
  scratch: ToothLabelAnchorScratch,
): THREE.Vector3 | null {
  const geometry = mesh.geometry;
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  const sphere = geometry.boundingSphere;
  if (!sphere) return null;
  camera.getWorldPosition(scratch.cameraPosition);
  mesh.worldToLocal(scratch.cameraPosition);
  scratch.direction.subVectors(scratch.cameraPosition, sphere.center);
  if (scratch.direction.lengthSq() < 1e-12) return null;
  return scratch.localAnchor
    .copy(sphere.center)
    .addScaledVector(scratch.direction.normalize(), sphere.radius * 1.01);
}

export function toothLabelAnchor(mesh: THREE.Mesh, camera: THREE.Camera): THREE.Vector3 | null {
  return toothLabelSurfaceAnchor(mesh, camera, createToothLabelAnchorScratch());
}

/**
 * `indirect` keeps the index buffer untouched (the default build reorders triangles in
 * place, which would mutate the cached source crown). Implemented by three-mesh-bvh
 * 0.8.3 (`DEFAULT_OPTIONS.indirect`) but missing from its type declarations.
 */
const INDIRECT_BVH = { indirect: true } as Parameters<typeof computeBoundsTree>[0];

/** Row-major `rigidPose` 4x4 into three.js column-major elements at `offset`. */
export function writeColumnMajor(target: Float64Array | number[], offset: number, m: Mat4): void {
  for (let row = 0; row < 4; row += 1) {
    for (let col = 0; col < 4; col += 1) target[offset + col * 4 + row] = m[row][col];
  }
}

function vec3(value: readonly number[]): Vec3 {
  return [value[0], value[1], value[2]];
}

function noop(): void {}

function createToothNumberLabel(
  text: string,
  geometry: THREE.BufferGeometry,
  mesh: THREE.Mesh,
  occluders: () => Iterable<THREE.Mesh>,
): THREE.Sprite {
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const bounds = geometry.boundingBox;
  if (!bounds) throw new Error("tooth_number_label_bounds_unavailable");
  const size = bounds.getSize(new THREE.Vector3());

  const canvas = document.createElement("canvas");
  let context = canvas.getContext("2d");
  if (!context) throw new Error("tooth_number_label_canvas_unavailable");
  const font = '400 62px "Times New Roman", serif';
  context.font = font;
  const paddingX = 18;
  const textWidth = Math.ceil(context.measureText(text).width);
  canvas.width = textWidth + paddingX * 2;
  canvas.height = 88;
  context = canvas.getContext("2d");
  if (!context) throw new Error("tooth_number_label_canvas_unavailable");
  context.font = font;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillStyle = "#000000";
  context.fillText(text, canvas.width / 2, canvas.height / 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  const badgeHeight = Math.max(
    1.8,
    Math.min(3.5, Math.min(size.x, size.y) * 0.55, (size.x * 0.8 * canvas.height) / canvas.width),
  );
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  );
  sprite.renderOrder = 10;
  sprite.scale.set((canvas.width / canvas.height) * badgeHeight, badgeHeight, 1);
  bounds.getCenter(sprite.position);
  const anchorScratch = createToothLabelAnchorScratch();
  const lastCameraMatrix = new THREE.Matrix4();
  const lastMeshMatrix = new THREE.Matrix4();
  const cameraWorld = new THREE.Vector3();
  const anchorWorld = new THREE.Vector3();
  const occluderCenter = new THREE.Vector3();
  const toCenter = new THREE.Vector3();
  const towardAnchor = new THREE.Vector3();
  let anchorCached = false;
  sprite.onBeforeRender = (_renderer, _scene, camera) => {
    if (!anchorCached || !lastCameraMatrix.equals(camera.matrixWorld) ||
        !lastMeshMatrix.equals(mesh.matrixWorld)) {
      const anchor = fastToothLabelAnchor(mesh, camera, anchorScratch);
      if (!anchor) return;
      lastCameraMatrix.copy(camera.matrixWorld);
      lastMeshMatrix.copy(mesh.matrixWorld);
      anchorCached = true;
      sprite.position.copy(anchor);
      sprite.updateMatrix();
      sprite.updateMatrixWorld(true);
    }
    camera.getWorldPosition(cameraWorld);
    anchorWorld.copy(sprite.position).applyMatrix4(mesh.matrixWorld);
    towardAnchor.subVectors(anchorWorld, cameraWorld);
    const anchorDistance = towardAnchor.length();
    towardAnchor.divideScalar(Math.max(anchorDistance, 1e-9));
    let hidden = false;
    for (const other of occluders()) {
      if (other === mesh || !other.visible) continue;
      const sphere = other.geometry.boundingSphere;
      if (!sphere) continue;
      occluderCenter.copy(sphere.center).applyMatrix4(other.matrixWorld);
      toCenter.subVectors(occluderCenter, cameraWorld);
      const along = toCenter.dot(towardAnchor);
      const radius = sphere.radius * other.matrixWorld.getMaxScaleOnAxis() * 0.7;
      if (along <= 0 || along >= anchorDistance - radius * 0.2) continue;
      if (toCenter.lengthSq() - along * along < radius * radius) {
        hidden = true;
        break;
      }
    }
    (sprite.material as THREE.SpriteMaterial).opacity = hidden ? 0 : 1;
  };
  sprite.raycast = noop;
  sprite.userData = { role: "tooth-number-label", presentationOnly: true };
  return sprite;
}

const FRONT = new THREE.Vector3(0, 0.05, 1);

export class PoseScene {
  readonly scene = new THREE.Scene();
  /** Same lens as Screen 2 (`StageViewer`) so the scan reads at the same size. */
  readonly camera = new THREE.PerspectiveCamera(28, 1, 0.1, 5000);
  readonly hierarchy: CaseSceneHierarchy = createCaseSceneHierarchy();
  readonly stats: PoseSceneStats = {
    geometriesBuilt: 0,
    bvhBuilt: 0,
    materialsCreated: 0,
    meshesCreated: 0,
    stagingsApplied: 0,
    stageChanges: 0,
    renderRequests: 0,
    renders: 0,
  };

  private renderer: RendererLike | null;
  private readonly requestFrame: (callback: () => void) => number;
  private readonly renderFrame: () => void;
  private renderPending = false;
  private disposed = false;

  private sessionId: string | null = null;
  private readonly geometries = new Map<string, THREE.BufferGeometry>();
  private readonly displayCapGeometries = new Map<string, THREE.BufferGeometry>();
  private readonly nodes = new Map<ToothRef, ToothNode>();
  private toothLabels = new Map<ToothRef, string>();
  private toothLabelsVisible = false;
  private readonly poseListeners = new Set<(toothRef: ToothRef | null) => void>();
  private readonly ghostMaterial: THREE.MeshStandardMaterial;
  private pickables: THREE.Mesh[] = [];
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();

  private stagingId: string | null = null;
  private stageMatrices: Float64Array | null = null;
  private stageCount = 0;
  private slots: ToothNode[] = [];
  private stage = 0;
  private ghostsVisible = false;
  private selection: ToothRef[] = [];
  private selectionHighlight = true;
  private wireframe = false;
  private hovered: ToothRef | null = null;
  private displayYawDeg = 0;
  private readonly yawQuat = new THREE.Quaternion();
  private readonly basisQuat = new THREE.Quaternion();
  private readonly dentalFrameQuat = new THREE.Quaternion();
  private findings = new Map<ToothRef, FindingTint>();
  private readonly contextMeshes = new Map<Arch, THREE.Mesh>();
  private contextMaterial: THREE.MeshStandardMaterial | null = null;
  private overlayRender: (() => void) | null = null;
  private displayMeshes = new Map<ToothRef, THREE.Mesh>();
  private gingivaResponseStatus: GingivaResponseStatus = "BLOCKED_UNAVAILABLE";
  private gingivaRest = new Map<Arch, Float32Array>();
  private gingivaSkin = new Map<Arch, { weights: GingivaWeight[]; order: ToothRef[] }>();
  private lastFit: { direction: THREE.Vector3; position: THREE.Vector3 } | null = null;
  private viewportSize: { width: number; height: number } | null = null;
  private readonly fitFill: number | null;
  private readonly gingivaPresentation: "standard" | "verify";
  private readonly fitVisibleOnly: boolean;
  private readonly contactShadow: boolean;
  private readonly calmFinish: boolean;
  private readonly deferBvh: boolean;
  private readonly bvhQueue: THREE.BufferGeometry[] = [];
  private shadow: THREE.Mesh | null = null;
  private glideHandle: number | null = null;
  private bvhHandle: number | null = null;

  constructor(options: PoseSceneOptions = {}) {
    this.fitFill = options.fitFill ?? null;
    this.gingivaPresentation = options.gingivaPresentation ?? "verify";
    this.fitVisibleOnly = options.fitVisibleOnly === true;
    this.contactShadow = options.contactShadow === true;
    this.calmFinish = options.calmFinish === true;
    this.deferBvh = options.deferBvh === true;
    this.renderer = options.renderer ?? null;
    this.requestFrame =
      options.requestFrame ??
      (typeof requestAnimationFrame === "function"
        ? (callback) => requestAnimationFrame(callback)
        : (callback) => setTimeout(callback, 16));
    this.renderFrame = () => {
      this.renderPending = false;
      if (this.disposed || !this.renderer) return;
      this.renderer.render(this.scene, this.camera);
      this.overlayRender?.();
      this.stats.renders += 1;
    };
    this.scene.name = "Screen3PoseScene";
    this.scene.add(this.hierarchy.allContent);
    // Same studio as Verify Teeth (StageViewer): one lighting rig for both screens.
    installDentalStudioLighting(this.scene);
    this.ghostMaterial = new THREE.MeshStandardMaterial({
      color: GHOST_COLOR,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      roughness: 0.6,
    });
    this.stats.materialsCreated += 1;
  }

  get loadedSessionId(): string | null {
    return this.sessionId;
  }

  get currentStage(): number {
    return this.stage;
  }

  get stageTotal(): number {
    return this.stageCount;
  }

  get toothRefs(): ToothRef[] {
    return [...this.nodes.keys()];
  }

  /** Subscribe to stage and drag pose changes without routing pointer-rate updates through React. */
  onPoseChange(listener: (toothRef: ToothRef | null) => void): () => void {
    this.poseListeners.add(listener);
    return () => this.poseListeners.delete(listener);
  }

  setRenderer(renderer: RendererLike | null): void {
    this.renderer = renderer;
    this.requestRender();
  }

  supportsWebGLOverlays(): boolean {
    return this.renderer instanceof THREE.WebGLRenderer;
  }

  /**
   * Build the scene for a session once. Re-loading the same session with the same
   * crown hashes only refreshes roles; crowns already built are reused by hash.
   */
  load(input: PoseSceneLoadInput): void {
    this.assertLive();
    for (const tooth of input.teeth) {
      const crown = input.crowns.get(tooth.tooth_ref);
      if (!crown) throw new PoseSceneError("crown_missing", { tooth_ref: tooth.tooth_ref });
      if (
        crown.crownBindingSha256 !== tooth.crown_binding_sha256 ||
        crown.toothRef !== tooth.tooth_ref
      ) {
        throw new PoseSceneError("crown_binding_mismatch", { tooth_ref: tooth.tooth_ref });
      }
    }
    const same =
      this.sessionId === input.sessionId &&
      input.teeth.length === this.nodes.size &&
      input.teeth.every(
        (tooth) => this.nodes.get(tooth.tooth_ref)?.hash === tooth.crown_binding_sha256,
      );
    if (same) {
      this.setTeethState(input.teeth);
      return;
    }
    this.clearTeeth();
    const used = new Set<string>();
    for (const tooth of input.teeth) {
      const crown = input.crowns.get(tooth.tooth_ref)!;
      used.add(crown.crownBindingSha256);
      this.addTooth(tooth, this.geometryFor(crown));
    }
    for (const [hash, geometry] of this.geometries) {
      if (!used.has(hash)) {
        disposeGeometry(geometry);
        this.geometries.delete(hash);
        this.displayCapGeometries.get(hash)?.dispose();
        this.displayCapGeometries.delete(hash);
      }
    }
    this.sessionId = input.sessionId;
    this.refreshPickables();
    this.fitToContent();
    this.requestRender();
    if (this.deferBvh && this.bvhQueue.length > 0 && this.bvhHandle === null) {
      this.bvhHandle = this.requestFrame(this.pumpBvh);
      performance.mark("pose-scene-frame-ready");
    }
  }

  private geometryFor(crown: CrownGeometry): THREE.BufferGeometry {
    const existing = this.geometries.get(crown.crownBindingSha256);
    if (existing) return existing;
    const geometry = new THREE.BufferGeometry();
    geometry.name = crown.toothRef;
    geometry.setAttribute("position", new THREE.BufferAttribute(crown.positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(crown.index, 1));
    const normalsStart = performance.now();
    geometry.computeVertexNormals();
    performance.measure("screen3-crown-normals", { start: normalsStart, end: performance.now() });
    if (!this.deferBvh) {
      computeBoundsTree.call(geometry, INDIRECT_BVH);
      this.stats.bvhBuilt += 1;
    }
    geometry.computeBoundingSphere();
    geometry.userData.crownBindingSha256 = crown.crownBindingSha256;
    const capStart = performance.now();
    const displayCap = experimentalDisplayCapFor(crown);
    performance.measure("screen3-crown-display-cap", { start: capStart, end: performance.now() });
    geometry.userData.experimentalDisplayCapState = displayCap.state;
    if (displayCap.state === "unavailable") {
      geometry.userData.experimentalDisplayCapReason = displayCap.reason;
    }
    if (displayCap.state === "created") {
      const capGeometry = new THREE.BufferGeometry();
      capGeometry.name = `${crown.toothRef}:experimental-display-cap`;
      capGeometry.setAttribute("position", new THREE.BufferAttribute(displayCap.cap.positions, 3));
      capGeometry.setIndex(new THREE.BufferAttribute(displayCap.cap.index, 1));
      capGeometry.computeVertexNormals();
      capGeometry.computeBoundingSphere();
      capGeometry.userData = {
        provenance: DataProvenance.Experimental,
        sourceVertexIndices: displayCap.cap.sourceVertexIndices,
        sourceFaceIndices: null,
        role: "experimental-display-cap",
      };
      this.displayCapGeometries.set(crown.crownBindingSha256, capGeometry);
    }
    this.geometries.set(crown.crownBindingSha256, geometry);
    this.stats.geometriesBuilt += 1;
    return geometry;
  }

  private readonly pumpBvh = (): void => {
    this.bvhHandle = null;
    if (this.disposed) return;
    const geometry = this.bvhQueue.shift();
    if (!geometry) return;
    if (!(geometry as BvhGeometry).boundsTree) {
      computeBoundsTree.call(geometry, INDIRECT_BVH);
      this.stats.bvhBuilt += 1;
    }
    if (this.bvhQueue.length > 0) this.bvhHandle = this.requestFrame(this.pumpBvh);
    else this.requestRender();
  };

  private flushBvh(): void {
    if (this.bvhHandle !== null) {
      cancelAnimationFrame(this.bvhHandle);
      this.bvhHandle = null;
    }
    for (const geometry of this.bvhQueue) {
      if (!(geometry as BvhGeometry).boundsTree) {
        computeBoundsTree.call(geometry, INDIRECT_BVH);
        this.stats.bvhBuilt += 1;
      }
    }
    this.bvhQueue.length = 0;
    this.requestRender();
  }

  private addTooth(tooth: SceneTooth, geometry: THREE.BufferGeometry): void {
    const material = createEnamelMaterial(tooth.arch, "verify");
    this.stats.materialsCreated += 1;
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = tooth.tooth_ref;
    mesh.matrixAutoUpdate = false;
    mesh.raycast = acceleratedRaycast;
    mesh.userData = {
      toothRef: tooth.tooth_ref,
      arch: tooth.arch,
      role: tooth.role,
      screen3: true,
    };
    const ghost = new THREE.Mesh(geometry, this.ghostMaterial);
    ghost.name = `${tooth.tooth_ref}:target`;
    ghost.matrixAutoUpdate = false;
    ghost.visible = false;
    ghost.raycast = noop;
    ghost.userData = { toothRef: tooth.tooth_ref, presentationOnly: true, role: "target-ghost" };
    const capGeometry = this.displayCapGeometries.get(tooth.crown_binding_sha256) ?? null;
    let displayCap: ToothNode["displayCap"] = null;
    let ghostDisplayCap: ToothNode["ghostDisplayCap"] = null;
    if (capGeometry) {
      displayCap = new THREE.Mesh(
        capGeometry,
        new THREE.MeshStandardMaterial({
          color: 0xc98e42,
          roughness: 0.78,
          side: THREE.DoubleSide,
        }),
      );
      displayCap.name = `${tooth.tooth_ref}:experimental-display-cap`;
      displayCap.raycast = noop;
      displayCap.userData = {
        toothRef: tooth.tooth_ref,
        role: "experimental-display-cap",
        provenance: DataProvenance.Experimental,
        presentationOnly: true,
        excludedFromAnalysis: true,
        excludedFromValidation: true,
        excludedFromExport: true,
      };
      mesh.add(displayCap);
      ghostDisplayCap = new THREE.Mesh(capGeometry, this.ghostMaterial);
      ghostDisplayCap.name = `${tooth.tooth_ref}:experimental-display-cap-ghost`;
      ghostDisplayCap.raycast = noop;
      ghostDisplayCap.userData = {
        ...displayCap.userData,
        role: "experimental-display-cap-ghost",
        presentationOnly: true,
      };
      ghost.add(ghostDisplayCap);
    }
    this.stats.meshesCreated += 2;
    const node: ToothNode = {
      ref: tooth.tooth_ref,
      arch: tooth.arch,
      role: tooth.role,
      requiresReview: tooth.requires_review,
      hash: tooth.crown_binding_sha256,
      pivot: vec3(tooth.pose.pivot_mm),
      mesh,
      ghost,
      displayCap,
      ghostDisplayCap,
      toothNumberLabel: null,
      toothNumberLabelText: null,
      slot: -1,
      preview: false,
    };
    (tooth.arch === "upper" ? this.hierarchy.upperTeeth : this.hierarchy.lowerTeeth).add(mesh);
    this.hierarchy.treatmentLayer.add(ghost);
    this.nodes.set(tooth.tooth_ref, node);
    this.applyAppearance(node);
  }

  setToothLabels(labels: ReadonlyMap<ToothRef, string>, visible: boolean): void {
    this.toothLabels = new Map(labels);
    this.toothLabelsVisible = visible;
    let changed = false;
    for (const node of this.nodes.values()) changed = this.updateToothLabel(node) || changed;
    if (changed) this.requestRender();
  }

  private updateToothLabel(node: ToothNode): boolean {
    const badgeText = fdiBadgeText(this.toothLabels.get(node.ref));
    const text = badgeText;
    if (!text) {
      if (!node.toothNumberLabel) return false;
      this.disposeToothLabel(node);
      return true;
    }

    if (node.toothNumberLabel && node.toothNumberLabelText !== text) {
      this.disposeToothLabel(node);
    }
    if (!this.toothLabelsVisible) {
      if (!node.toothNumberLabel) return false;
      const changed = node.toothNumberLabel.visible;
      node.toothNumberLabel.visible = false;
      return changed;
    }
    if (node.toothNumberLabel) {
      const changed = !node.toothNumberLabel.visible;
      node.toothNumberLabel.visible = true;
      return changed;
    }

    const label = createToothNumberLabel(
      text,
      node.mesh.geometry,
      node.mesh,
      () => this.pickables,
    );
    node.mesh.add(label);
    node.toothNumberLabel = label;
    node.toothNumberLabelText = text;
    return true;
  }

  private disposeToothLabel(node: ToothNode): void {
    const label = node.toothNumberLabel;
    if (!label) return;
    node.mesh.remove(label);
    const material = label.material as THREE.SpriteMaterial;
    material.map?.dispose();
    material.dispose();
    node.toothNumberLabel = null;
    node.toothNumberLabelText = null;
  }

  private clearTeeth(): void {
    for (const display of this.displayMeshes.values()) {
      display.removeFromParent();
      display.geometry.dispose();
      (display.material as THREE.Material).dispose();
    }
    this.displayMeshes.clear();
    for (const node of this.nodes.values()) {
      this.disposeToothLabel(node);
      node.mesh.removeFromParent();
      node.ghost.removeFromParent();
      node.mesh.material.dispose();
      node.displayCap?.material.dispose();
    }
    this.nodes.clear();
    this.slots = [];
    this.stageMatrices = null;
    this.stagingId = null;
    this.stageCount = 0;
    this.stage = 0;
    this.selection = [];
    this.hovered = null;
    this.findings = new Map();
    this.pickables = [];
  }

  /** Roles / review flags of a new head version; no rebuild. */
  setTeethState(
    teeth: readonly Pick<SceneTooth, "tooth_ref" | "role" | "requires_review">[],
  ): void {
    let changed = false;
    for (const tooth of teeth) {
      const node = this.nodes.get(tooth.tooth_ref);
      if (!node || (node.role === tooth.role && node.requiresReview === tooth.requires_review))
        continue;
      node.role = tooth.role;
      node.requiresReview = tooth.requires_review;
      node.mesh.userData.role = tooth.role;
      this.applyAppearance(node);
      changed = true;
    }
    if (changed) {
      this.updateGhostVisibility();
      this.requestRender();
    }
  }

  /**
   * Precompute every stage matrix of a pose-only staging. Teeth outside `tooth_order`
   * (EXCLUDED) keep the identity (Stage 0) matrix.
   */
  setStaging(staging: StagingDocument): void {
    this.assertLive();
    if (staging.staging_id === this.stagingId && this.stageMatrices) return;
    const order = staging.tooth_order;
    const count = staging.stage_count;
    if (!Number.isInteger(count) || count < 1 || staging.stages.length !== count) {
      throw new PoseSceneError("staging_invalid", { reason: "stage_count" });
    }
    if (staging.pivots_mm.length !== order.length) {
      throw new PoseSceneError("staging_invalid", { reason: "pivots" });
    }
    const slots = order.map((ref) => {
      const node = this.nodes.get(ref);
      if (!node) throw new PoseSceneError("staging_tooth_unknown", { tooth_ref: ref });
      return node;
    });
    slots.forEach((node, i) => {
      const pivot = staging.pivots_mm[i];
      if (pivot.some((value, axis) => Math.abs(value - node.pivot[axis]) > 1e-9)) {
        throw new PoseSceneError("staging_pivot_mismatch", { tooth_ref: node.ref });
      }
    });
    const matrices = new Float64Array(count * order.length * 16);
    staging.stages.forEach((stage, k) => {
      if (stage.index !== k || stage.poses.length !== order.length) {
        throw new PoseSceneError("staging_invalid", { reason: "stage", index: k });
      }
      stage.poses.forEach((pose, i) => {
        if (pose.length !== 7)
          throw new PoseSceneError("staging_invalid", { reason: "pose", index: k });
        const q: Quat = [pose[0], pose[1], pose[2], pose[3]];
        const t: Vec3 = [pose[4], pose[5], pose[6]];
        writeColumnMajor(matrices, (k * order.length + i) * 16, poseMatrix(slots[i].pivot, q, t));
      });
    });
    for (const node of this.nodes.values()) {
      node.slot = -1;
      if (!node.preview) node.mesh.matrix.identity();
      node.ghost.matrix.identity();
      node.mesh.matrixWorldNeedsUpdate = true;
      node.ghost.matrixWorldNeedsUpdate = true;
    }
    slots.forEach((node, i) => {
      node.slot = i;
      node.ghost.matrix.fromArray(matrices, ((count - 1) * order.length + i) * 16);
    });
    this.slots = slots;
    this.stageMatrices = matrices;
    this.stageCount = count;
    this.stagingId = staging.staging_id;
    this.stats.stagingsApplied += 1;
    this.updateGhostVisibility();
    this.setStage(Math.min(Math.max(this.stage, 0), count - 1));
  }

  /**
   * Demo-only blend between two stored stage matrices. Clinical calls use `setStage`,
   * which still applies the target matrix immediately.
   */
  glideStage(index: number, milliseconds: number): void {
    const matrices = this.stageMatrices;
    const from = this.stage;
    if (
      !matrices ||
      milliseconds <= 0 ||
      from === index ||
      !Number.isInteger(index) ||
      index < 0 ||
      index >= this.stageCount
    ) {
      this.setStage(index);
      return;
    }
    if (this.glideHandle !== null) {
      cancelAnimationFrame(this.glideHandle);
      this.glideHandle = null;
    }
    const started = performance.now();
    const count = this.slots.length;
    const fromBase = from * count * 16;
    const toBase = index * count * 16;
    const step = (now: number) => {
      if (this.disposed || this.stageMatrices !== matrices) return;
      const t = Math.min(1, (now - started) / milliseconds);
      const eased = t * t * (3 - 2 * t);
      for (let slot = 0; slot < count; slot += 1) {
        const node = this.slots[slot];
        if (node.preview) continue;
        const elements = node.mesh.matrix.elements;
        const fromAt = fromBase + slot * 16;
        const toAt = toBase + slot * 16;
        for (let item = 0; item < 16; item += 1) {
          elements[item] =
            matrices[fromAt + item] + (matrices[toAt + item] - matrices[fromAt + item]) * eased;
        }
        node.mesh.matrixWorldNeedsUpdate = true;
        this.copyDisplayMatrix(node.ref);
      }
      this.poseAcceptedGingiva();
      this.requestRender();
      this.notifyPoseChange(null);
      if (t < 1) this.glideHandle = requestAnimationFrame(step);
      else {
        this.glideHandle = null;
        this.setStage(index);
      }
    };
    this.glideHandle = requestAnimationFrame(step);
  }

  /** Transforms only: 16 numbers per staged tooth, then one render request. */
  setStage(index: number): void {
    if (this.glideHandle !== null) {
      cancelAnimationFrame(this.glideHandle);
      this.glideHandle = null;
    }
    const matrices = this.stageMatrices;
    if (!matrices || !Number.isInteger(index) || index < 0 || index >= this.stageCount) return;
    const slots = this.slots;
    const n = slots.length;
    const base = index * n * 16;
    for (let i = 0; i < n; i += 1) {
      const node = slots[i];
      if (node.preview) continue;
      node.mesh.matrix.fromArray(matrices, base + i * 16);
      node.mesh.matrixWorldNeedsUpdate = true;
      this.copyDisplayMatrix(node.ref);
    }
    this.poseAcceptedGingiva();
    this.stage = index;
    this.stats.stageChanges += 1;
    this.notifyPoseChange(null);
    this.requestRender();
  }

  /** Ephemeral pose (gizmo/inspector preview) about the tooth's fixed pivot; `null` restores. */
  setPreviewPose(
    toothRef: ToothRef,
    pose: { rotation_wxyz: Quat; translation_mm: Vec3 } | null,
  ): void {
    const node = this.nodes.get(toothRef);
    if (!node) return;
    if (pose === null) {
      node.preview = false;
      if (this.stageMatrices && node.slot >= 0) {
        node.mesh.matrix.fromArray(
          this.stageMatrices,
          (this.stage * this.slots.length + node.slot) * 16,
        );
      } else {
        node.mesh.matrix.identity();
      }
    } else {
      const elements = node.mesh.matrix.elements;
      writeColumnMajor(
        elements,
        0,
        poseMatrix(node.pivot, pose.rotation_wxyz, pose.translation_mm),
      );
      node.preview = true;
    }
    node.mesh.matrixWorldNeedsUpdate = true;
    this.copyDisplayMatrix(toothRef);
    this.poseAcceptedGingiva();
    this.notifyPoseChange(toothRef);
    this.requestRender();
  }

  /** Remove derived cervical presentation teeth; they are presentation-only, never an authority. */
  clearSolidToothDisplays(): void {
    let changed = false;
    for (const [toothRef, display] of this.displayMeshes) {
      display.removeFromParent();
      display.geometry.dispose();
      (display.material as THREE.Material).dispose();
      this.displayMeshes.delete(toothRef);
      const node = this.nodes.get(toothRef);
      if (node) {
        node.mesh.castShadow = true;
        node.mesh.receiveShadow = true;
        this.applyAppearance(node);
      }
      changed = true;
    }
    if (changed) this.requestRender();
  }

  /**
   * Closed display tooth for one clinical crown. This API is retained for presentation
   * compatibility but the viewport must not use it as an authoritative moved tooth.
   */
  setSolidTooth(toothRef: ToothRef, positions: Float32Array, index: Uint32Array): void {
    const node = this.nodes.get(toothRef);
    if (!node) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    geometry.computeVertexNormals();
    const previous = this.displayMeshes.get(toothRef);
    const material = createEnamelMaterial(node.arch, "verify");
    material.side = THREE.DoubleSide;
    material.roughness = 0.28;
    material.clearcoat = 0.65;
    material.clearcoatRoughness = 0.2;
    material.polygonOffset = true;
    material.polygonOffsetFactor = -2;
    material.polygonOffsetUnits = -2;
    const mesh = previous ?? new THREE.Mesh(geometry, material);
    if (previous) {
      previous.geometry.dispose();
      (previous.material as THREE.Material).dispose();
      mesh.material = material;
    }
    mesh.geometry = geometry;
    mesh.name = `${toothRef}:solid`;
    mesh.matrixAutoUpdate = false;
    mesh.raycast = noop;
    mesh.userData = { toothRef, presentationOnly: true, role: "solid-tooth" };
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    if (!previous) node.mesh.parent?.add(mesh);
    this.displayMeshes.set(toothRef, mesh);
    this.copyDisplayMatrix(toothRef);
    const clinical = node.mesh.material as THREE.MeshStandardMaterial;
    clinical.transparent = true;
    clinical.opacity = 0;
    clinical.depthWrite = false;
    node.mesh.castShadow = false;
    node.mesh.receiveShadow = false;
    this.requestRender();
  }

  /** Rim weights for the gingiva currently in the scene. `order` matches the weight tooth index. */
  get gingivaResponse(): GingivaResponseStatus {
    return this.gingivaResponseStatus;
  }

  setGingivaFollow(
    arch: Arch,
    order: readonly ToothRef[],
    weights: readonly GingivaWeight[],
  ): void {
    // T2 intentionally blocks pose-following. This module has no validated, revision-bound
    // anatomical gingiva region, so the weighted collar method must not run in Treatment Plan.
    this.gingivaRest.delete(arch);
    this.gingivaSkin.delete(arch);
    this.gingivaResponseStatus = "BLOCKED_UNSUPPORTED";
    void order;
    void weights;
  }

  setSelection(refs: readonly ToothRef[]): void {
    const next = refs.filter((ref, i) => this.nodes.has(ref) && refs.indexOf(ref) === i);
    const before = new Set(this.selection);
    const primaryBefore = this.selection[0] ?? null;
    this.selection = next;
    const touched = new Set<ToothRef>([...before, ...next]);
    let changed = false;
    for (const ref of touched) {
      const wasSelected = before.has(ref);
      const isSelected = next.includes(ref);
      const primaryChanged = (ref === primaryBefore) !== (ref === next[0]);
      if (wasSelected !== isSelected || primaryChanged) {
        this.applyAppearance(this.nodes.get(ref)!);
        changed = true;
      }
    }
    if (changed) this.requestRender();
  }

  setSelectionHighlight(enabled: boolean): void {
    if (enabled === this.selectionHighlight) return;
    this.selectionHighlight = enabled;
    for (const node of this.nodes.values()) this.applyAppearance(node);
    this.requestRender();
  }

  setWireframe(enabled: boolean): void {
    if (enabled === this.wireframe) return;
    this.wireframe = enabled;
    for (const node of this.nodes.values()) this.applyAppearance(node);
    this.requestRender();
  }

  get selectedRefs(): ToothRef[] {
    return [...this.selection];
  }

  setHover(toothRef: ToothRef | null): void {
    const next = toothRef && this.nodes.has(toothRef) ? toothRef : null;
    if (next === this.hovered) return;
    const previous = this.hovered;
    this.hovered = next;
    for (const ref of [previous, next]) if (ref) this.applyAppearance(this.nodes.get(ref)!);
    this.requestRender();
  }

  setGhostsVisible(visible: boolean): void {
    if (visible === this.ghostsVisible) return;
    this.ghostsVisible = visible;
    this.updateGhostVisibility();
    this.requestRender();
  }

  /**
   * Presentation-only rotation of all content about `axis` through the S origin. It never
   * reaches a pose, a request or the store; teeth and the gizmo handle keep their S-space
   * local transforms beneath it.
   */
  setDisplayYaw(degrees: number, axis: Vec3 = [0, 0, 1]): void {
    if (!Number.isFinite(degrees)) return;
    const direction = new THREE.Vector3(axis[0], axis[1], axis[2]);
    if (direction.lengthSq() === 0) return;
    this.yawQuat.setFromAxisAngle(direction.normalize(), (degrees * Math.PI) / 180);
    this.displayYawDeg = degrees;
    this.applyContentOrientation();
  }

  get displayYaw(): number {
    return this.displayYawDeg;
  }

  /**
   * Presentation-only orientation of S so the arch reads clinically (superior up,
   * anterior towards the default camera). Like display yaw it lives on `allContent` only;
   * poses, pivots and requests stay in S. `null` restores the identity.
   */
  setClinicalBasis(basis: ClinicalBasis | null): void {
    if (!basis) {
      this.basisQuat.identity();
    } else {
      const superior = new THREE.Vector3(...vec3(basis.superior)).normalize();
      const anterior = new THREE.Vector3(...vec3(basis.anterior));
      anterior.addScaledVector(superior, -anterior.dot(superior)).normalize();
      const left = new THREE.Vector3().crossVectors(superior, anterior).normalize();
      if (![superior, anterior, left].every((v) => Number.isFinite(v.x) && v.lengthSq() > 0.5))
        return;
      // Rows map S onto the world: x = patient left, y = superior, z = anterior.
      // prettier-ignore
      const rotation = new THREE.Matrix4().set(
        left.x, left.y, left.z, 0,
        superior.x, superior.y, superior.z, 0,
        anterior.x, anterior.y, anterior.z, 0,
        0, 0, 0, 1,
      );
      this.basisQuat.setFromRotationMatrix(rotation);
    }
    this.applyContentOrientation();
    this.fitToContent();
  }

  /** Presentation-only smart dental frame, equivalent to the Prepare Scans display frame. */
  setDentalDisplayFrame(frame: { pitchRadians?: number; yawRadians: number; rollRadians: number } | null): void {
    if (!frame) {
      this.dentalFrameQuat.identity();
    } else {
      this.dentalFrameQuat.setFromEuler(
        new THREE.Euler(frame.pitchRadians ?? 0, frame.yawRadians, frame.rollRadians, "XYZ"),
      );
    }
    this.applyContentOrientation();
    this.fitToContent();
  }

  private applyContentOrientation(): void {
    const basisDental = new THREE.Quaternion().multiplyQuaternions(this.basisQuat, this.dentalFrameQuat);
    this.hierarchy.allContent.quaternion.multiplyQuaternions(basisDental, this.yawQuat);
    this.hierarchy.allContent.updateMatrixWorld(true);
    this.notifyPoseChange(null);
    this.requestRender();
  }

  /** Drawn after every scene frame on the same renderer (the view cube); `null` removes it. */
  setOverlayRender(render: (() => void) | null): void {
    this.overlayRender = render;
    this.requestRender();
  }

  /** Camera preset in the clinically oriented world (see `setClinicalBasis`). */
  viewPreset(preset: ViewPreset): void {
    const [x, y, z] = VIEW_DIRECTIONS[preset];
    this.fitToContent(new THREE.Vector3(x, y, z));
  }

  /**
   * Static gingiva/arch surface of one arch (presentation only): never posed, staged,
   * picked or validated. `null` removes it.
   */
  setArchContext(
    arch: Arch,
    context: { positions: Float32Array; index: Uint32Array; baseFaceStart?: number } | null,
  ): void {
    this.assertLive();
    this.gingivaRest.delete(arch);
    this.gingivaSkin.delete(arch);
    this.gingivaResponseStatus = context ? "STATIC_PRESENTATION_ONLY" : "BLOCKED_UNAVAILABLE";
    const previous = this.contextMeshes.get(arch);
    if (previous) {
      previous.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry && mesh !== previous) mesh.geometry.dispose();
      });
      previous.removeFromParent();
      previous.geometry.dispose();
      this.contextMeshes.delete(arch);
    }
    if (context) {
      this.contextMaterial ??= new THREE.MeshStandardMaterial({
        ...preparedBaseGingivaProfile(this.gingivaPresentation),
        side: THREE.DoubleSide,
        ...(this.calmFinish ? { roughness: 0.88, envMapIntensity: 0.08 } : {}),
      });
      // Screen 2 supplies one indexed arch surface. Keeping it in one draw preserves
      // the shared seam vertices, avoids a second base mesh, and computes normals once.
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(context.positions, 3));
      geometry.setIndex(new THREE.BufferAttribute(context.index, 1));
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      const mesh = new THREE.Mesh(geometry, this.contextMaterial);
      mesh.name = `${arch}:context`;
      mesh.raycast = noop;
      mesh.userData = { arch, presentationOnly: true, role: "arch-context" };
      (arch === "upper" ? this.hierarchy.upperGingiva : this.hierarchy.lowerGingiva).add(mesh);
      this.contextMeshes.set(arch, mesh);
    }
    // The framing includes the gingiva; refit only while the camera is still where the
    // automatic fit left it, never after the doctor has moved the view.
    const fit = this.lastFit;
    if (fit && this.camera.position.distanceTo(fit.position) < 1e-6) {
      this.fitToContent(fit.direction);
    }
    this.requestRender();
  }

  contextMesh(arch: Arch): THREE.Mesh | null {
    return this.contextMeshes.get(arch) ?? null;
  }

  /** Contact/collision tints of the current stage (presentation of a current result). */
  setFindings(findings: ReadonlyMap<ToothRef, FindingTint>): void {
    const before = this.findings;
    const next = new Map([...findings].filter(([ref]) => this.nodes.has(ref)));
    this.findings = next;
    let changed = false;
    for (const ref of new Set([...before.keys(), ...next.keys()])) {
      const a = before.get(ref);
      const b = next.get(ref);
      if (a?.kind === b?.kind && a?.origin === b?.origin) continue;
      this.applyAppearance(this.nodes.get(ref)!);
      changed = true;
    }
    if (changed) this.requestRender();
  }

  findingOf(toothRef: ToothRef): FindingTint | null {
    return this.findings.get(toothRef) ?? null;
  }

  setArchVisible(arch: Arch, visible: boolean): void {
    setArchGroupVisibility(this.hierarchy, arch, visible);
    this.refreshPickables();
    this.notifyPoseChange(null);
    this.requestRender();
  }

  /** `tooth_ref` under a pointer in normalized device coordinates, or null. */
  pickAttachment(ndcX: number, ndcY: number): string | null {
    this.scene.updateMatrixWorld(true);
    this.pointer.set(ndcX, ndcY);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.scene.children, true);
    for (const hit of hits) {
      let object: THREE.Object3D | null = hit.object;
      while (object) {
        if (typeof object.userData.attachmentId === "string") return object.userData.attachmentId;
        object = object.parent;
      }
    }
    return null;
  }

  pick(ndcX: number, ndcY: number): ToothRef | null {
    if (this.bvhQueue.length > 0) this.flushBvh();
    if (this.pickables.length === 0) return null;
    this.scene.updateMatrixWorld();
    this.pointer.set(ndcX, ndcY);
    const hit = pickToothFromPointer(this.raycaster, this.camera, this.pointer, this.pickables);
    const ref = hit?.object.userData.toothRef;
    return typeof ref === "string" && this.nodes.has(ref) ? ref : null;
  }

  /** Current tooth mesh matrix (column-major), for inspection and tests. */
  toothMatrix(toothRef: ToothRef): readonly number[] | null {
    return this.nodes.get(toothRef)?.mesh.matrix.elements ?? null;
  }

  toothMesh(toothRef: ToothRef): THREE.Mesh | null {
    return this.nodes.get(toothRef)?.mesh ?? null;
  }

  derivedToothDisplayCount(): number {
    return this.displayMeshes.size;
  }

  ghostMesh(toothRef: ToothRef): THREE.Mesh | null {
    return this.nodes.get(toothRef)?.ghost ?? null;
  }

  resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    const fit = this.lastFit;
    const untouched = fit && this.camera.position.distanceTo(fit.position) < 1e-6 ? fit : null;
    this.viewportSize = { width, height };
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(width, height, false);
    if (untouched) this.fitToContent(untouched.direction);
    this.requestRender();
  }

  fitToContent(direction: THREE.Vector3 = FRONT): void {
    const shown = (object: THREE.Object3D) => {
      if (!this.fitVisibleOnly) return true;
      for (let current: THREE.Object3D | null = object; current; current = current.parent) {
        if (!current.visible) return false;
      }
      return true;
    };
    const crowns = [...this.nodes.values()].map((node) => node.mesh).filter(shown);
    const contexts = [...this.contextMeshes.values()].filter(shown);
    const meshes =
      crowns.length > 0
        ? [...crowns, ...contexts]
        : [...this.nodes.values()].map((node) => node.mesh);
    if (meshes.length === 0) return;
    this.scene.updateMatrixWorld();
    const bounds = computeObjectBounds(meshes);
    if (bounds.isEmpty()) return;
    // Screen 2 frames every step with the scan framing; matching it keeps the scan the same size.
    const metrics = this.viewportSize
      ? framingViewportMetrics({
          ...this.viewportSize,
          scanPrimary: this.fitFill == null,
          fill: this.fitFill ?? PRESENTATION_FIT_FILL.treatmentPlan,
        })
      : {
          aspect: this.camera.aspect,
          fill: (this.fitFill ?? PRESENTATION_FIT_FILL.treatmentPlan) * MODEL_PRESENTATION_SCALE,
        };
    const fit = cameraPositionForBounds(
      bounds,
      direction,
      this.camera.fov,
      Math.max(metrics.aspect, 1e-4),
      metrics.fill,
    );
    this.camera.position.copy(fit.position);
    this.camera.near = Math.max(fit.sphere.radius / 100, 0.01);
    this.camera.far = fit.sphere.radius * 100 + fit.position.distanceTo(fit.target);
    this.camera.lookAt(fit.target);
    this.camera.updateProjectionMatrix();
    this.camera.userData.target = fit.target.toArray();
    this.lastFit = { direction: direction.clone(), position: fit.position.clone() };
    this.placeContactShadow(bounds);
    this.requestRender();
  }

  private placeContactShadow(bounds: THREE.Box3): void {
    if (!this.contactShadow || bounds.isEmpty()) return;
    if (!this.shadow) {
      const geometry = new THREE.CircleGeometry(1, 48);
      geometry.rotateX(-Math.PI / 2);
      const material = new THREE.MeshBasicMaterial({
        color: 0x05070a,
        transparent: true,
        opacity: 0.2,
        depthWrite: false,
        toneMapped: false,
      });
      this.shadow = new THREE.Mesh(geometry, material);
      this.shadow.name = "demo-contact-shadow";
      this.shadow.raycast = noop;
      this.hierarchy.allContent.add(this.shadow);
    }
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    bounds.getSize(size);
    bounds.getCenter(center);
    this.hierarchy.allContent.updateMatrixWorld();
    const local = this.hierarchy.allContent.worldToLocal(center);
    const floor = this.hierarchy.allContent.worldToLocal(
      new THREE.Vector3(center.x, bounds.min.y, center.z),
    );
    this.shadow.position.set(local.x, floor.y - Math.max(size.y, 1) * 0.012, local.z);
    this.shadow.scale.setScalar(Math.max(size.x, size.z) * 0.46);
  }

  requestRender(): void {
    this.stats.renderRequests += 1;
    if (this.renderPending || this.disposed) return;
    this.renderPending = true;
    this.requestFrame(this.renderFrame);
  }

  dispose(): void {
    if (this.disposed) return;
    if (this.glideHandle !== null) cancelAnimationFrame(this.glideHandle);
    this.clearTeeth();
    for (const geometry of this.geometries.values()) disposeGeometry(geometry);
    this.geometries.clear();
    for (const geometry of this.displayCapGeometries.values()) geometry.dispose();
    this.displayCapGeometries.clear();
    for (const mesh of this.contextMeshes.values()) {
      mesh.removeFromParent();
      mesh.geometry.dispose();
    }
    this.contextMeshes.clear();
    this.shadow?.geometry.dispose();
    (this.shadow?.material as THREE.Material | undefined)?.dispose();
    this.shadow?.removeFromParent();
    this.contextMaterial?.dispose();
    this.ghostMaterial.dispose();
    this.poseListeners.clear();
    this.renderer = null;
    this.disposed = true;
  }

  private assertLive(): void {
    if (this.disposed) throw new PoseSceneError("scene_disposed");
  }

  private applyAppearance(node: ToothNode): void {
    const selected = this.selectionHighlight && this.selection.includes(node.ref);
    const primary = selected && this.selection[0] === node.ref;
    const look = toothAppearance({
      arch: node.arch,
      role: node.role,
      requiresReview: node.requiresReview,
      selected,
      primary,
      hovered: this.hovered === node.ref,
    });
    const finding = this.findings.get(node.ref);
    if (finding && !look.transparent) {
      const tint = finding.kind === "collision" ? COLLISION_COLOR : CONTACT_COLOR;
      const strength = finding.origin === "plan" ? 0.9 : 0.72;
      if (!this.selection.includes(node.ref)) {
        look.color = scratchColor
          .setHex(look.color)
          .lerp(new THREE.Color(tint), 0.55 * strength)
          .getHex();
      }
      look.emissive = tint;
      look.emissiveIntensity = Math.max(look.emissiveIntensity, 0.35 * strength);
    }
    if (this.calmFinish) {
      look.roughness = Math.max(look.roughness, 0.58);
      look.envMapIntensity = Math.min(look.envMapIntensity, 0.2);
      if (selected) {
        look.emissive = look.color;
        look.emissiveIntensity = Math.max(look.emissiveIntensity, primary ? 0.08 : 0.04);
      }
    }
    const material = node.mesh.material;
    material.wireframe = this.wireframe;
    if (node.displayCap) node.displayCap.material.wireframe = this.wireframe;
    material.color.setHex(look.color);
    material.emissive.setHex(look.emissive);
    material.emissiveIntensity = look.emissiveIntensity;
    material.roughness = look.roughness;
    material.envMapIntensity = look.envMapIntensity;
    material.opacity = look.opacity;
    material.depthWrite = look.depthWrite;
    if (material.transparent !== look.transparent) {
      material.transparent = look.transparent;
      material.needsUpdate = true;
    }
    const display = this.displayMeshes.get(node.ref);
    if (display) {
      material.transparent = true;
      material.opacity = 0;
      material.depthWrite = false;
      const shown = display.material as THREE.MeshPhysicalMaterial;
      shown.wireframe = this.wireframe;
      shown.color.setHex(selected ? look.color : 0xf4f0ea);
      shown.emissive.setHex(look.emissive);
      shown.emissiveIntensity = look.emissiveIntensity;
      shown.roughness = 0.28;
      shown.clearcoat = 0.65;
      shown.clearcoatRoughness = 0.2;
      shown.envMapIntensity = 0.55;
    }
    node.mesh.userData.visualRole = look.role;
  }

  private updateGhostVisibility(): void {
    for (const node of this.nodes.values()) {
      node.ghost.visible = this.ghostsVisible && node.slot >= 0 && node.role === "ACTIVE";
    }
  }

  private copyDisplayMatrix(toothRef: ToothRef): void {
    const node = this.nodes.get(toothRef);
    const display = this.displayMeshes.get(toothRef);
    if (!node || !display) return;
    display.matrix.copy(node.mesh.matrix);
    display.matrixWorldNeedsUpdate = true;
  }

  private poseAcceptedGingiva(): void {
    for (const [arch, skin] of this.gingivaSkin) {
      const mesh = this.contextMeshes.get(arch);
      const rest = this.gingivaRest.get(arch);
      const attribute = mesh?.geometry.getAttribute("position");
      if (!mesh || !rest || !attribute) continue;
      const matrices = skin.order.map((ref) => {
        const elements = this.nodes.get(ref)?.mesh.matrix.elements;
        return elements
          ? Float32Array.from(elements)
          : new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      });
      const out = attribute.array as Float32Array;
      poseGingiva(rest, skin.weights, matrices, out);
      attribute.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
    }
  }

  private refreshPickables(): void {
    this.pickables = [...this.nodes.values()]
      .map((node) => node.mesh)
      .filter((mesh) => {
        for (let object: THREE.Object3D | null = mesh; object; object = object.parent) {
          if (!object.visible) return false;
        }
        return true;
      });
  }

  private notifyPoseChange(toothRef: ToothRef | null): void {
    for (const listener of this.poseListeners) listener(toothRef);
  }
}

function disposeGeometry(geometry: THREE.BufferGeometry): void {
  if ((geometry as BvhGeometry).boundsTree) disposeBoundsTree.call(geometry);
  geometry.dispose();
}
