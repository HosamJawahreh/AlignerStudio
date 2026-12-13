/**
 * FV-04.1 presentation layer for sealed model instances.
 *
 * Point partitions are not tooth surfaces. A mesh built here is
 * DERIVED_PRESENTATION / PRESENTATION_ONLY, never observed anatomy.
 * The treatment gizmo is not attached to these objects.
 */

import * as THREE from "three";

export interface Fv04DerivedTriangles {
  positions: readonly (readonly [number, number, number])[];
  indices: readonly (readonly [number, number, number])[];
  sourceSha256: string;
  preparedSha256: string;
  evidenceRunId: string;
}

export interface Fv04ViewerInstance {
  instanceId: string;
  rawModelClass: number | null;
  modelConfidence: number | null;
  reviewState: string;
  surface: "NOT_AVAILABLE" | "FACE_INDEX_PARTITION";
  visible: boolean;
  selected: boolean;
  /** Explicit presentation coordinates. Not a clinical surface. */
  presentationCoordinates?: readonly (readonly [number, number, number])[];
  /** Triangles taken from a validated prepared-mesh map. Never a proxy sphere. */
  derivedTriangles?: Fv04DerivedTriangles;
}

export interface Fv04Availability {
  status: "NOT_AVAILABLE" | "AVAILABLE" | "COMPUTED_GEOMETRIC";
  reason: string | null;
  clinical: false;
}

const PRESENTATION_TRUTH = "PRESENTATION_ONLY";
const PRESENTATION_CLASS = "DERIVED_PRESENTATION";

/** Stable display color. It is not a tooth number and not a clinical class. */
export function instanceSeparationColor(instanceId: string): number {
  let hash = 2166136261;
  for (let index = 0; index < instanceId.length; index += 1) {
    hash ^= instanceId.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  const hue = (18 + ((hash >>> 0) % 28)) / 360;
  const saturation = 0.22 + ((hash >>> 8) % 12) / 100;
  const lightness = 0.58 + ((hash >>> 16) % 10) / 100;
  return new THREE.Color().setHSL(hue, saturation, lightness).getHex();
}

export function fv04GizmoState(): Fv04Availability {
  return {
    status: "NOT_AVAILABLE",
    reason: "treatment_gizmo_not_attached_to_model_instances",
    clinical: false,
  };
}

export function fv04MeasurementState(
  surface: Fv04ViewerInstance["surface"],
  points: readonly THREE.Vector3[],
): Fv04Availability & { distance: number | null } {
  if (surface !== "FACE_INDEX_PARTITION" || points.length !== 2) {
    return {
      status: "NOT_AVAILABLE",
      reason: "surface_geometry_absent",
      clinical: false,
      distance: null,
    };
  }
  return {
    status: "COMPUTED_GEOMETRIC",
    reason: null,
    clinical: false,
    distance: points[0].distanceTo(points[1]),
  };
}

export function fv04CollisionState(instances: readonly Fv04ViewerInstance[]): Fv04Availability {
  const hasSurface = instances.some((instance) => instance.surface === "FACE_INDEX_PARTITION");
  if (!hasSurface) {
    return { status: "NOT_AVAILABLE", reason: "surface_geometry_absent", clinical: false };
  }
  return { status: "NOT_AVAILABLE", reason: "collision_not_computed", clinical: false };
}

export function cadMeshEligibleForGizmo(mesh: THREE.Object3D): false {
  void mesh;
  return false;
}

export function buildFv04PresentationGroup(instances: readonly Fv04ViewerInstance[]): {
  group: THREE.Group;
  meshes: THREE.Mesh[];
} {
  const group = new THREE.Group();
  group.name = "Fv04Presentation";
  const meshes: THREE.Mesh[] = [];
  for (const instance of instances) {
    const coordinates = instance.presentationCoordinates;
    if (!coordinates || coordinates.length === 0) continue;
    const centroid = coordinates.reduce(
      (sum, point) =>
        [sum[0] + point[0], sum[1] + point[1], sum[2] + point[2]] as [number, number, number],
      [0, 0, 0] as [number, number, number],
    );
    const scale = 1 / coordinates.length;
    const baseColor = instanceSeparationColor(instance.instanceId);
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.15, 12, 8),
      new THREE.MeshStandardMaterial({ color: baseColor, roughness: 0.38, metalness: 0.02 }),
    );
    mesh.name = `fv04-presentation-${instance.instanceId}`;
    mesh.position.set(centroid[0] * scale, centroid[1] * scale, centroid[2] * scale);
    mesh.visible = instance.visible;
    mesh.userData = {
      cadInstanceId: instance.instanceId,
      rawModelClass: instance.rawModelClass,
      modelConfidence: instance.modelConfidence,
      reviewState: instance.reviewState,
      fdi: null,
      truthState: PRESENTATION_TRUTH,
      geometryClass: PRESENTATION_CLASS,
      observedAnatomy: false,
      clinicalSurface: false,
      surface: instance.surface,
      baseColor,
      presentationOnly: true,
    };
    applyFv04Highlight(mesh, instance.selected && instance.visible);
    group.add(mesh);
    meshes.push(mesh);
  }
  return { group, meshes };
}

/** Changes material only. Position and vertex buffers stay put. */
export function applyFv04Highlight(mesh: THREE.Mesh, highlighted: boolean): void {
  const material = mesh.material as THREE.MeshStandardMaterial;
  const baseColor = typeof mesh.userData.baseColor === "number" ? mesh.userData.baseColor : 0x8fa4b8;
  material.color.setHex(highlighted ? 0xfff4df : baseColor);
  material.emissive.setHex(highlighted ? 0x6b4a1e : 0x000000);
  material.emissiveIntensity = highlighted ? 0.55 : 0;
  material.roughness = highlighted ? 0.28 : 0.38;
}

export function setFv04Visible(mesh: THREE.Mesh, visible: boolean): void {
  mesh.visible = visible;
  if (!visible) applyFv04Highlight(mesh, false);
}

export function pickFv04Instance(
  raycaster: THREE.Raycaster,
  camera: THREE.Camera,
  pointer: THREE.Vector2,
  meshes: readonly THREE.Object3D[],
): { instanceId: string; point: THREE.Vector3 } | null {
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects([...meshes], false);
  const hit = hits.find((item) => {
    const data = item.object.userData as { cadInstanceId?: string; clinicalSurface?: boolean };
    return (
      item.object.visible &&
      typeof data.cadInstanceId === "string" &&
      data.clinicalSurface === false
    );
  });
  if (!hit) return null;
  const instanceId = (hit.object.userData as { cadInstanceId: string }).cadInstanceId;
  return { instanceId, point: hit.point.clone() };
}

export interface Fv04OverlayState {
  selectedInstanceIds: string[];
  visibility: Record<string, boolean>;
  undo: { selectedInstanceIds: string[]; visibility: Record<string, boolean> }[];
  redo: { selectedInstanceIds: string[]; visibility: Record<string, boolean> }[];
}

export function fv04InstancesFromReview(
  instances: readonly {
    instance_id?: string;
    raw_model_class?: number | null;
    confidence?: number | null;
    review_state?: string;
    visible?: boolean;
  }[],
  selectedInstanceId: string | null = null,
): Fv04ViewerInstance[] {
  return instances.flatMap((instance) => {
    if (typeof instance.instance_id !== "string" || instance.instance_id.length === 0) return [];
    return [
      {
        instanceId: instance.instance_id,
        rawModelClass: instance.raw_model_class ?? null,
        modelConfidence: instance.confidence ?? null,
        reviewState: instance.review_state ?? "MODEL_PREDICTION",
        surface: "NOT_AVAILABLE" as const,
        visible: instance.visible !== false,
        selected: instance.instance_id === selectedInstanceId,
      },
    ];
  });
}

export function createFv04Overlay(instanceIds: readonly string[]): Fv04OverlayState {
  return {
    selectedInstanceIds: [],
    visibility: Object.fromEntries(instanceIds.map((id) => [id, true])),
    undo: [],
    redo: [],
  };
}

export function applyFv04Overlay(
  state: Fv04OverlayState,
  action: "select" | "set_visibility" | "clear_selection" | "undo" | "redo" | "assign_fdi",
  payload: {
    selectedInstanceIds?: readonly string[];
    instanceId?: string;
    visible?: boolean;
    fdi?: number;
  },
): Fv04OverlayState {
  if (action === "assign_fdi" || payload.fdi != null) {
    throw new Error("Model class IDs are not FDI numbers.");
  }
  const before = {
    selectedInstanceIds: [...state.selectedInstanceIds],
    visibility: { ...state.visibility },
  };
  if (action === "undo") {
    const prior = state.undo[state.undo.length - 1];
    if (!prior) throw new Error("Nothing to undo.");
    return {
      selectedInstanceIds: [...prior.selectedInstanceIds],
      visibility: { ...prior.visibility },
      undo: state.undo.slice(0, -1),
      redo: [...state.redo, before],
    };
  }
  if (action === "redo") {
    const next = state.redo[state.redo.length - 1];
    if (!next) throw new Error("Nothing to redo.");
    return {
      selectedInstanceIds: [...next.selectedInstanceIds],
      visibility: { ...next.visibility },
      undo: [...state.undo, before],
      redo: state.redo.slice(0, -1),
    };
  }
  const next: Fv04OverlayState = {
    selectedInstanceIds: [...state.selectedInstanceIds],
    visibility: { ...state.visibility },
    undo: [...state.undo, before],
    redo: [],
  };
  if (action === "select") {
    const requested = payload.selectedInstanceIds ?? [];
    if (requested.some((id) => !(id in next.visibility)))
      throw new Error("Unknown model instance id.");
    next.selectedInstanceIds = [...new Set(requested)];
  } else if (action === "set_visibility") {
    if (
      payload.instanceId == null ||
      !(payload.instanceId in next.visibility) ||
      typeof payload.visible !== "boolean"
    ) {
      throw new Error("Visibility requires a known instance id.");
    }
    next.visibility[payload.instanceId] = payload.visible;
  } else if (action === "clear_selection") {
    next.selectedInstanceIds = [];
  }
  return next;
}
