/**
 * Tooth-frame gizmo for the single selected tooth (blueprint §9.4).
 *
 * - A handle `Object3D` is a child of `allContent` (the presentation parent). Its local
 *   position is the current pivot `c + t` and its local orientation is the CURRENT tooth
 *   frame `R·F`, so `TransformControls` in local space shows the tooth's mesial, facial
 *   and occlusal axes. The handle's local transform is in case space S: a presentation
 *   rotation on `allContent` is undone exactly by reading local, never world, values.
 * - A drag is read as a CURRENT-frame increment: `Δt_local = (R·F)ᵀ(p_now − p_start)` and
 *   `q_local = q_startᵀ ⊗ q_now`. Rotation acts about the handle origin = current pivot.
 * - Preview is display-only (`frame_increment_to_world`, then `compose_increment`, applied
 *   as a mesh matrix). No request is sent while dragging.
 * - Release sends one `POST /edits/increment` (`source: "gizmo"`) through the planning
 *   store. The server pose then replaces the preview and is compared with it (≤ 1e-9).
 * - Hidden for multi-selection (no multi-tooth gizmo) and away from the target stage;
 *   disabled for LOCKED, EXCLUDED, REQUIRES_REVIEW teeth and read-only sessions.
 */

import * as THREE from "three";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import {
  IDENTITY_INCREMENT,
  currentFrameMatrix,
  isIdentityIncrement,
  previewPose,
  type PoseValue,
  type ToothIncrement,
} from "../movement";
import {
  mutationsAllowed,
  poseRefusal,
  toothView,
  type MutationOutcome,
  type PlanningState,
  type PlanningStore,
} from "../planningStore";
import {
  canonicalQuaternion,
  matrixToQuaternion,
  quaternionMultiply,
  type Mat3,
  type Quat,
} from "../rigidPose";
import type { QuatWire, ToothFrameDocument, ToothRef, Vec3Wire } from "../types";
import type { PoseScene } from "./PoseScene";

export type GizmoMode = "translate" | "rotate";
export type GizmoStatus = "hidden" | "disabled" | "ready" | "dragging" | "committing";

export const PREVIEW_TOLERANCE = 1e-9;
const TRANSLATION_NOISE_MM = 1e-12;
const ROTATION_NOISE = 1e-15;

export interface GizmoTarget {
  toothRef: ToothRef;
  versionId: string;
  pivot: Vec3Wire;
  rotation: QuatWire;
  translation: Vec3Wire;
  frame: ToothFrameDocument;
  /** CURRENT tooth frame `R·F`, row-major. */
  current: Mat3;
}

export interface GizmoCommitCheck {
  toothRef: ToothRef;
  increment: ToothIncrement;
  preview: PoseValue;
  server: PoseValue;
  maxDifference: number;
  withinTolerance: boolean;
}

export interface GizmoStats {
  previews: number;
  commits: number;
  cancels: number;
}

export interface ToothFrameGizmoOptions {
  scene: PoseScene;
  planning: PlanningStore;
  domElement: HTMLElement;
  camera?: THREE.Camera;
  createControls?: (camera: THREE.Camera, domElement: HTMLElement) => TransformControls;
  logger?: Pick<Console, "warn">;
}

interface Drag {
  target: GizmoTarget;
  startPosition: THREE.Vector3;
  startQuaternion: THREE.Quaternion;
  cancelled: boolean;
  preview: PoseValue | null;
}

type Listener = (gizmo: ToothFrameGizmo) => void;

function wire(q: Quat): QuatWire {
  return [q[0], q[1], q[2], q[3]];
}

/** Max of the quaternion (sign-free) and translation differences, as the server compares. */
export function poseDifference(a: PoseValue, b: PoseValue): number {
  const same = Math.max(...a.rotation_wxyz.map((v, i) => Math.abs(v - b.rotation_wxyz[i])));
  const opposite = Math.max(...a.rotation_wxyz.map((v, i) => Math.abs(v + b.rotation_wxyz[i])));
  const translation = Math.max(
    ...a.translation_mm.map((v, i) => Math.abs(v - b.translation_mm[i])),
  );
  return Math.max(Math.min(same, opposite), translation);
}

/**
 * CURRENT-frame increment between a start and a current handle transform, both local to
 * the S-aligned parent. `current` is `R·F` (row-major) of the pose the drag started from.
 */
export function handleIncrement(
  current: Mat3,
  startPosition: THREE.Vector3,
  startQuaternion: THREE.Quaternion,
  position: THREE.Vector3,
  quaternion: THREE.Quaternion,
): ToothIncrement {
  const d = [
    position.x - startPosition.x,
    position.y - startPosition.y,
    position.z - startPosition.z,
  ];
  const translation = [0, 1, 2].map((k) => {
    const value = current[0][k] * d[0] + current[1][k] * d[1] + current[2][k] * d[2];
    return Math.abs(value) < TRANSLATION_NOISE_MM ? 0 : value;
  }) as Vec3Wire;
  if (quaternion.equals(startQuaternion)) {
    return { rotation_wxyz: [...IDENTITY_INCREMENT.rotation_wxyz], translation_mm: translation };
  }
  const start: Quat = [
    startQuaternion.w,
    -startQuaternion.x,
    -startQuaternion.y,
    -startQuaternion.z,
  ];
  const now: Quat = [quaternion.w, quaternion.x, quaternion.y, quaternion.z];
  const raw = quaternionMultiply(start, now).map((v) => (Math.abs(v) < ROTATION_NOISE ? 0 : v));
  return {
    rotation_wxyz: wire(canonicalQuaternion([raw[0], raw[1], raw[2], raw[3]])),
    translation_mm: translation,
  };
}

export class ToothFrameGizmo {
  readonly handle = new THREE.Object3D();
  readonly controls: TransformControls;
  readonly stats: GizmoStats = { previews: 0, commits: 0, cancels: 0 };
  lastCheck: GizmoCommitCheck | null = null;
  lastOutcome: MutationOutcome | null = null;

  private readonly scene: PoseScene;
  private readonly planning: PlanningStore;
  private readonly logger: Pick<Console, "warn">;
  private readonly unsubscribe: () => void;
  private readonly listeners = new Set<Listener>();
  private statusValue: GizmoStatus = "hidden";
  private reasonValue: string | null = null;
  private targetValue: GizmoTarget | null = null;
  private drag: Drag | null = null;
  private pending: Promise<void> = Promise.resolve();
  private modeValue: GizmoMode = "translate";
  private enabledValue = true;
  private disposed = false;

  constructor(options: ToothFrameGizmoOptions) {
    this.scene = options.scene;
    this.planning = options.planning;
    this.logger = options.logger ?? console;
    const camera = options.camera ?? options.scene.camera;
    this.controls = options.createControls
      ? options.createControls(camera, options.domElement)
      : new TransformControls(camera, options.domElement);
    this.controls.setSpace("local");
    this.controls.setMode(this.modeValue);
    this.controls.enabled = false;
    this.handle.name = "screen3-tooth-frame-gizmo-handle";
    this.handle.userData = { presentationOnly: true, role: "tooth-frame-gizmo" };
    this.scene.hierarchy.allContent.add(this.handle);
    this.scene.scene.add(this.controls);
    this.controls.addEventListener("mouseDown", this.onMouseDown);
    this.controls.addEventListener("objectChange", this.onObjectChange);
    this.controls.addEventListener("mouseUp", this.onMouseUp);
    this.controls.addEventListener("change", this.onChange);
    this.unsubscribe = this.planning.subscribe((state) => this.sync(state));
    this.sync(this.planning.getState());
  }

  get status(): GizmoStatus {
    return this.statusValue;
  }

  /** Why the gizmo is hidden or disabled (server error code where one applies). */
  get reason(): string | null {
    return this.reasonValue;
  }

  get target(): GizmoTarget | null {
    return this.targetValue;
  }

  get mode(): GizmoMode {
    return this.modeValue;
  }

  /** True while the pointer is on a gizmo axis or dragging (suppresses tooth picking). */
  get engaged(): boolean {
    return this.controls.dragging || (this.controls.enabled && this.controls.axis !== null);
  }

  /** Resolves once the last release (and its commit, if any) is done. */
  settled(): Promise<void> {
    return this.pending;
  }

  onStatusChange(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  setMode(mode: GizmoMode): void {
    if (mode !== "translate" && mode !== "rotate") return;
    if (this.drag) this.cancel();
    this.modeValue = mode;
    this.controls.setMode(mode);
    this.scene.requestRender();
    this.emit();
  }

  setEnabled(enabled: boolean): void {
    if (enabled === this.enabledValue) return;
    this.enabledValue = enabled;
    if (!enabled && this.drag) this.cancel();
    this.sync(this.planning.getState());
  }

  /** Increment of the drag in progress, or null when not dragging. */
  currentIncrement(): ToothIncrement | null {
    const drag = this.drag;
    if (!drag || drag.cancelled) return null;
    return handleIncrement(
      drag.target.current,
      drag.startPosition,
      drag.startQuaternion,
      this.handle.position,
      this.handle.quaternion,
    );
  }

  /** Esc: drop the preview and restore the server pose; the release sends nothing. */
  cancel(): void {
    const drag = this.drag;
    if (!drag || drag.cancelled || this.statusValue !== "dragging") return;
    drag.cancelled = true;
    this.restoreHandle(drag);
    this.clearPreview(drag.target.toothRef);
    this.stats.cancels += 1;
  }

  /** Re-derive the target from the planning snapshot; never moves the handle mid-drag. */
  sync(state: PlanningState): void {
    if (this.disposed) return;
    if (this.drag) {
      if (this.statusValue === "dragging") {
        const headMoved = state.plan?.version_id !== this.drag.target.versionId;
        const reselected =
          state.selection.length !== 1 || state.selection[0] !== this.drag.target.toothRef;
        if (headMoved || reselected) this.cancel();
      }
      return;
    }
    const { status, reason, target } = this.evaluate(state);
    this.targetValue = target;
    if (status === "ready" && target) {
      this.placeHandle(target);
      if (this.controls.object !== this.handle) this.controls.attach(this.handle);
      this.controls.enabled = true;
    } else {
      if (target) this.placeHandle(target);
      this.controls.enabled = false;
      if (this.controls.object) this.controls.detach();
    }
    if (status !== this.statusValue || reason !== this.reasonValue) {
      this.statusValue = status;
      this.reasonValue = reason;
      this.scene.requestRender();
      this.emit();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unsubscribe();
    this.controls.removeEventListener("mouseDown", this.onMouseDown);
    this.controls.removeEventListener("objectChange", this.onObjectChange);
    this.controls.removeEventListener("mouseUp", this.onMouseUp);
    this.controls.removeEventListener("change", this.onChange);
    if (this.controls.object) this.controls.detach();
    this.controls.dispose();
    this.controls.removeFromParent();
    this.handle.removeFromParent();
    this.listeners.clear();
  }

  private evaluate(state: PlanningState): {
    status: GizmoStatus;
    reason: string | null;
    target: GizmoTarget | null;
  } {
    if (!this.enabledValue) return { status: "hidden", reason: "gizmo_off", target: null };
    if (state.phase !== "ready" || !state.plan) {
      return { status: "hidden", reason: null, target: null };
    }
    if (state.selection.length === 0) return { status: "hidden", reason: null, target: null };
    if (state.selection.length > 1) {
      return { status: "hidden", reason: "multi_tooth_gizmo_not_supported", target: null };
    }
    const ref = state.selection[0];
    const tooth = toothView(state, ref);
    const frame = state.frames?.tooth_frames[ref];
    const target: GizmoTarget | null =
      tooth && frame
        ? {
            toothRef: ref,
            versionId: state.plan.version_id,
            pivot: [...tooth.pose.pivot_mm],
            rotation: [...tooth.pose.rotation_wxyz],
            translation: [...tooth.pose.translation_mm],
            frame,
            current: currentFrameMatrix(frame, tooth.pose.rotation_wxyz),
          }
        : null;
    const refusal = poseRefusal(state, ref);
    if (refusal) return { status: "disabled", reason: refusal, target };
    if (!mutationsAllowed(state)) {
      return { status: "disabled", reason: "mutations_not_allowed", target };
    }
    const count = state.staging?.stage_count ?? 0;
    if (count > 0 && state.stageIndex !== count - 1) {
      return { status: "hidden", reason: "gizmo_edits_target_stage", target };
    }
    return { status: "ready", reason: null, target };
  }

  private placeHandle(target: GizmoTarget): void {
    const { pivot, translation } = target;
    const q = matrixToQuaternion(target.current);
    this.handle.position.set(
      pivot[0] + translation[0],
      pivot[1] + translation[1],
      pivot[2] + translation[2],
    );
    this.handle.quaternion.set(q[1], q[2], q[3], q[0]);
    this.handle.updateMatrix();
    this.handle.updateMatrixWorld(true);
  }

  private restoreHandle(drag: Drag): void {
    this.handle.position.copy(drag.startPosition);
    this.handle.quaternion.copy(drag.startQuaternion);
    this.handle.updateMatrixWorld(true);
  }

  private clearPreview(toothRef: ToothRef): void {
    this.scene.setPreviewPose(toothRef, null);
    this.planning.clearPreview(toothRef);
  }

  private emit(): void {
    for (const listener of this.listeners) listener(this);
  }

  private readonly onChange = (): void => {
    this.scene.requestRender();
  };

  private readonly onMouseDown = (): void => {
    const target = this.targetValue;
    if (this.statusValue !== "ready" || !target) return;
    this.drag = {
      target,
      startPosition: this.handle.position.clone(),
      startQuaternion: this.handle.quaternion.clone(),
      cancelled: false,
      preview: null,
    };
    this.statusValue = "dragging";
    this.emit();
  };

  private readonly onObjectChange = (): void => {
    const drag = this.drag;
    if (!drag || this.statusValue !== "dragging") return;
    if (drag.cancelled) {
      this.restoreHandle(drag);
      return;
    }
    const increment = this.currentIncrement()!;
    const { target } = drag;
    const preview = previewPose(
      { rotation_wxyz: target.rotation, translation_mm: target.translation },
      target.frame,
      increment,
    );
    drag.preview = preview;
    this.scene.setPreviewPose(target.toothRef, preview);
    this.planning.setPreview(target.toothRef, preview);
    this.stats.previews += 1;
  };

  private readonly onMouseUp = (): void => {
    const drag = this.drag;
    if (!drag || this.statusValue !== "dragging") return;
    const increment = drag.cancelled ? null : this.currentIncrement();
    if (!increment || isIdentityIncrement(increment)) {
      if (!drag.cancelled) this.clearPreview(drag.target.toothRef);
      this.drag = null;
      this.statusValue = "ready";
      this.sync(this.planning.getState());
      this.emit();
      return;
    }
    this.statusValue = "committing";
    this.emit();
    this.pending = this.commit(drag, increment);
  };

  private async commit(drag: Drag, increment: ToothIncrement): Promise<void> {
    const ref = drag.target.toothRef;
    const preview =
      drag.preview ??
      previewPose(
        { rotation_wxyz: drag.target.rotation, translation_mm: drag.target.translation },
        drag.target.frame,
        increment,
      );
    try {
      const outcome = await this.planning.incrementEdit(
        ref,
        increment.rotation_wxyz,
        increment.translation_mm,
        "gizmo",
      );
      this.lastOutcome = outcome;
      if (outcome.status === "committed") {
        this.stats.commits += 1;
        const tooth = toothView(this.planning.getState(), ref);
        if (tooth) {
          const server: PoseValue = {
            rotation_wxyz: [...tooth.pose.rotation_wxyz],
            translation_mm: [...tooth.pose.translation_mm],
          };
          const maxDifference = poseDifference(preview, server);
          this.lastCheck = {
            toothRef: ref,
            increment,
            preview,
            server,
            maxDifference,
            withinTolerance: maxDifference <= PREVIEW_TOLERANCE,
          };
          if (maxDifference > PREVIEW_TOLERANCE) {
            this.logger.warn("screen3 gizmo preview differs from the server pose", this.lastCheck);
          }
        }
      }
    } finally {
      this.clearPreview(ref);
      this.drag = null;
      this.statusValue = "ready";
      this.sync(this.planning.getState());
      this.emit();
    }
  }
}
