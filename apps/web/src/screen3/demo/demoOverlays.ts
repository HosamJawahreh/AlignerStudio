/** Live geometric findings and tooth-attached auxiliaries for the Screen 3 viewport. */

import * as THREE from "three";
import type { PoseScene } from "../scene/PoseScene";
import type { ToothRef } from "../types";

export type AttachmentShape = "rectangular" | "beveled" | "ellipsoid";
export type AttachmentTransformMode = "translate" | "rotate" | "scale";
export type FindingOverlayKind = "contact" | "collision" | "proximity";

export interface DemoIprMark {
  id: string;
  a: ToothRef;
  b: ToothRef;
  label: string;
  /** Demo-only control. Never interpreted as a clinical reduction prescription. */
  amountMm?: number | null;
  /** Exact validator measurement when available, or a live mesh separation. */
  measurementMm?: number | null;
  kind?: FindingOverlayKind;
  origin?: "validator" | "live_geometry";
  stageIndex?: number;
}

export interface DemoAttachment {
  id: string;
  toothRef: ToothRef;
  label: string;
  shape: AttachmentShape;
  /** Local position in the owning tooth frame, in millimetres. */
  position?: [number, number, number];
  /** Local quaternion `[x, y, z, w]` in the owning tooth frame. */
  quaternion?: [number, number, number, number];
  scale?: [number, number, number];
  /** Kept for old demo records; production placements use position/quaternion. */
  offset: [number, number, number];
  turnDeg: number;
}

export interface LiveGeometryThresholds {
  proximityMm: number;
  contactMm: number;
  collisionMm: number;
}

export function findingBadgeText(kind: FindingOverlayKind, measurementMm: number | null): string {
  if (measurementMm === null || !Number.isFinite(measurementMm)) {
    return kind === "collision" ? "COLLISION" : kind === "contact" ? "CONTACT" : "GAP";
  }
  if (kind === "collision" && measurementMm.toFixed(2) === "0.00") return "HIT";
  return `${measurementMm.toFixed(2)} mm`;
}

const IPR_NAME = "demo-ipr-root";
const ATTACHMENT_NAME = "demo-attachment";
const COLLISION_COLOR = 0xe98780;
const CONTACT_COLOR = 0xe8bd68;
const PROXIMITY_COLOR = 0x63a8cf;
const scratchMatrix = new THREE.Matrix4();
const scratchInverse = new THREE.Matrix4();
const scratchLeftBounds = new THREE.Sphere();
const scratchRightBounds = new THREE.Sphere();
const pendingOverlayJobs = new WeakMap<PoseScene, () => void>();

type BvhGeometry = THREE.BufferGeometry & {
  boundsTree?: {
    closestPointToGeometry?: (
      geometry: THREE.BufferGeometry,
      matrix: THREE.Matrix4,
      targetA?: { point?: THREE.Vector3; distance?: number; faceIndex?: number | null },
      targetB?: { point?: THREE.Vector3; distance?: number; faceIndex?: number | null },
    ) => { point?: THREE.Vector3; distance?: number; faceIndex?: number | null } | null;
    intersectsGeometry?: (geometry: THREE.BufferGeometry, matrix: THREE.Matrix4) => boolean;
  };
};

interface SurfacePair {
  pointA: THREE.Vector3;
  pointB: THREE.Vector3;
  distanceMm: number;
  intersects: boolean;
}

function attachmentGeometry(shape: AttachmentShape): THREE.BufferGeometry {
  if (shape === "rectangular") return new THREE.BoxGeometry(3.2, 1.6, 0.9);
  if (shape === "beveled") {
    const geometry = new THREE.CylinderGeometry(0.25, 1.5, 1.1, 4);
    geometry.rotateX(Math.PI / 2);
    return geometry;
  }
  const geometry = new THREE.SphereGeometry(0.9, 20, 14);
  geometry.scale(1.7, 0.85, 0.6);
  return geometry;
}

function surfacePointForCamera(
  mesh: THREE.Mesh,
  camera: THREE.Camera,
): {
  point: THREE.Vector3;
  normal: THREE.Vector3;
} {
  const position = mesh.geometry.getAttribute("position");
  if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
  const center = mesh.geometry.boundingBox!.getCenter(new THREE.Vector3());
  const view = mesh.worldToLocal(camera.position.clone()).sub(center).normalize();
  const normals = mesh.geometry.getAttribute("normal");
  const point = new THREE.Vector3();
  const best = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const bestNormal = new THREE.Vector3();
  let score = Number.NEGATIVE_INFINITY;
  const stride = Math.max(1, Math.floor(position.count / 2400));
  for (let index = 0; index < position.count; index += stride) {
    point.fromBufferAttribute(position, index);
    if (normals) normal.fromBufferAttribute(normals, index).normalize();
    else normal.copy(point).sub(center).normalize();
    const facing = normal.dot(view);
    if (facing > score) {
      score = facing;
      best.copy(point);
      bestNormal.copy(normal);
    }
  }
  if (bestNormal.lengthSq() < 1e-8) bestNormal.copy(best).sub(center);
  if (bestNormal.lengthSq() < 1e-8) bestNormal.set(0, 0, 1);
  if (bestNormal.dot(best.clone().sub(center)) < 0) bestNormal.negate();
  bestNormal.normalize();
  best.addScaledVector(bestNormal, 0.22);
  return { point: best, normal: bestNormal };
}

/** Stable default placement in tooth-local coordinates, used when the doctor places a site. */
export function defaultAttachmentPose(
  scene: PoseScene | null,
  toothRef: ToothRef,
): { position: [number, number, number]; quaternion: [number, number, number, number] } | null {
  const tooth = scene?.toothMesh(toothRef);
  if (!tooth) return null;
  const surface = surfacePointForCamera(tooth, scene!.camera);
  const quaternion = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 0, 1),
    surface.normal,
  );
  return {
    position: [surface.point.x, surface.point.y, surface.point.z],
    quaternion: [quaternion.x, quaternion.y, quaternion.z, quaternion.w],
  };
}

function pairSurface(
  left: THREE.Mesh,
  right: THREE.Mesh,
  intersectionDistanceLimit?: number,
  maximumDistanceMm?: number,
): SurfacePair | null {
  left.updateWorldMatrix(true, false);
  right.updateWorldMatrix(true, false);
  if (maximumDistanceMm !== undefined && boundingSphereGap(left, right) > maximumDistanceMm) {
    return null;
  }
  const leftGeometry = left.geometry as BvhGeometry;
  const leftTree = leftGeometry.boundsTree;
  if (!leftTree?.closestPointToGeometry) return null;

  scratchInverse.copy(left.matrixWorld).invert();
  scratchMatrix.multiplyMatrices(scratchInverse, right.matrixWorld);
  const leftTarget: { point?: THREE.Vector3; distance?: number; faceIndex?: number | null } = {};
  const rightTarget: { point?: THREE.Vector3; distance?: number; faceIndex?: number | null } = {};
  const hit = leftTree.closestPointToGeometry(
    right.geometry,
    scratchMatrix,
    leftTarget,
    rightTarget,
  );
  if (!hit?.point || !rightTarget.point) return null;

  const pointA = left.localToWorld(hit.point.clone());
  // The BVH returns the first point in left-local space and the second in right-local space.
  const pointB = right.localToWorld(rightTarget.point.clone());
  const distanceMm = pointA.distanceTo(pointB);
  return {
    pointA,
    pointB,
    distanceMm,
    intersects:
      intersectionDistanceLimit !== undefined && distanceMm <= intersectionDistanceLimit
        ? (leftTree.intersectsGeometry?.(right.geometry, scratchMatrix) ?? false)
        : false,
  };
}

function boundingSphereGap(left: THREE.Mesh, right: THREE.Mesh): number {
  if (!left.geometry.boundingSphere) left.geometry.computeBoundingSphere();
  if (!right.geometry.boundingSphere) right.geometry.computeBoundingSphere();
  const leftBounds = left.geometry.boundingSphere;
  const rightBounds = right.geometry.boundingSphere;
  if (!leftBounds || !rightBounds || leftBounds.radius < 0 || rightBounds.radius < 0) return 0;
  scratchLeftBounds.copy(leftBounds).applyMatrix4(left.matrixWorld);
  scratchRightBounds.copy(rightBounds).applyMatrix4(right.matrixWorld);
  const centerDistance = scratchLeftBounds.center.distanceTo(scratchRightBounds.center);
  if (!Number.isFinite(centerDistance)) return 0;
  return Math.max(0, centerDistance - scratchLeftBounds.radius - scratchRightBounds.radius);
}

function archOfToothRef(ref: ToothRef): "upper" | "lower" | null {
  if (ref.startsWith("upper:")) return "upper";
  if (ref.startsWith("lower:")) return "lower";
  return null;
}

/** Re-evaluate only the moved tooth against its current crown neighbours during a drag. */
export function liveGeometryFindings(
  scene: PoseScene,
  movedTooth: ToothRef,
  toothRefs: readonly ToothRef[],
  thresholds: LiveGeometryThresholds,
  nameOf: (ref: ToothRef) => string,
): DemoIprMark[] {
  scene.scene.updateMatrixWorld(true);
  return toothRefs.flatMap((toothRef) => {
    if (toothRef === movedTooth) return [];
    const finding = liveGeometryFindingForPair(scene, movedTooth, toothRef, thresholds, nameOf);
    return finding ? [finding] : [];
  });
}

function liveGeometryFindingForPair(
  scene: PoseScene,
  movedTooth: ToothRef,
  toothRef: ToothRef,
  thresholds: LiveGeometryThresholds,
  nameOf: (ref: ToothRef) => string,
): DemoIprMark | null {
  const arch = archOfToothRef(movedTooth);
  if (!arch || archOfToothRef(toothRef) !== arch) return null;
  const moved = scene.toothMesh(movedTooth);
  if (!moved || !isObjectVisible(moved)) return null;
  const other = scene.toothMesh(toothRef);
  if (!other || !isObjectVisible(other)) return null;
  const collisionDistanceLimit = Math.max(thresholds.collisionMm, 1e-4);
  const maximumDistance = Math.max(
    thresholds.proximityMm,
    thresholds.contactMm,
    collisionDistanceLimit,
  );
  const pair = pairSurface(moved, other, collisionDistanceLimit, maximumDistance);
  if (!pair) return null;
  const isCollision = pair.intersects;
  const isContact = pair.distanceMm <= Math.max(thresholds.contactMm, 0);
  const isProximity = pair.distanceMm <= Math.max(thresholds.proximityMm, 0);
  if (!isCollision && !isContact && !isProximity) return null;
  const [a, b] = [movedTooth, toothRef].sort();
  const kind: FindingOverlayKind = isCollision ? "collision" : isContact ? "contact" : "proximity";
  return {
    id: `${kind}:${a}|${b}`,
    a,
    b,
    label: `${nameOf(a)} – ${nameOf(b)}`,
    measurementMm: pair.distanceMm,
    kind,
    origin: "live_geometry",
  };
}

export function liveGeometryFindingsForTeeth(
  scene: PoseScene,
  movedTeeth: readonly ToothRef[],
  toothRefs: readonly ToothRef[],
  thresholds: LiveGeometryThresholds,
  nameOf: (ref: ToothRef) => string,
): DemoIprMark[] {
  const moving = [...new Set(movedTeeth)].filter((ref) => toothRefs.includes(ref));
  // Broad group selections already have validator overlays; avoid an O(n²) main-thread scan.
  if (moving.length > 2) return [];
  const movingIndex = new Map(moving.map((ref, index) => [ref, index]));
  const candidates = moving.length === 2 ? moving : toothRefs;
  return moving.flatMap((ref) =>
    liveGeometryFindings(
      scene,
      ref,
      candidates.filter(
        (other) => !movingIndex.has(other) || movingIndex.get(ref)! < movingIndex.get(other)!,
      ),
      thresholds,
      nameOf,
    ),
  );
}

/** Check all visible crown pairs in small frame-sized batches so startup stays responsive. */
export function scheduleLiveGeometryFindings(
  scene: PoseScene,
  toothRefs: readonly ToothRef[],
  thresholds: LiveGeometryThresholds,
  nameOf: (ref: ToothRef) => string,
  onFindings: (findings: readonly DemoIprMark[]) => void,
): () => void {
  const refs = [...new Set(toothRefs)];
  let left = 0;
  let right = 1;
  let frame = 0;
  let cancelled = false;
  const pairsPerFrame = 2;
  const frameBudgetMs = 4;

  const cancel = () => {
    cancelled = true;
    if (frame) cancelAnimationFrame(frame);
  };
  const scanBatch = () => {
    if (cancelled) return;
    scene.scene.updateMatrixWorld(true);
    const findings: DemoIprMark[] = [];
    let checked = 0;
    const started = performance.now();
    while (left < refs.length - 1 && checked < pairsPerFrame &&
      (checked === 0 || performance.now() - started < frameBudgetMs)) {
      const finding = liveGeometryFindingForPair(
        scene,
        refs[left]!,
        refs[right]!,
        thresholds,
        nameOf,
      );
      if (finding) findings.push(finding);
      checked += 1;
      right += 1;
      if (right >= refs.length) {
        left += 1;
        right = left + 1;
      }
    }
    if (findings.length) onFindings(findings);
    if (left < refs.length - 1) frame = requestAnimationFrame(scanBatch);
  };
  frame = requestAnimationFrame(scanBatch);
  return cancel;
}

function isObjectVisible(object: THREE.Object3D): boolean {
  for (let current: THREE.Object3D | null = object; current; current = current.parent) {
    if (!current.visible) return false;
  }
  return true;
}

function ensureFindingGroup(root: THREE.Group, key: string, kind: FindingOverlayKind): THREE.Group {
  let group = root.children.find((object) => object.userData.findingKey === key) as
    THREE.Group | undefined;
  if (group) return group;
  group = new THREE.Group();
  group.name = `screen3-finding-${kind}`;
  group.userData.findingKey = key;
  const color =
    kind === "collision" ? COLLISION_COLOR : kind === "proximity" ? PROXIMITY_COLOR : CONTACT_COLOR;
  const lineGeometry = new THREE.BufferGeometry();
  lineGeometry.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(6), 3));
  const line = new THREE.Line(
    lineGeometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.78, depthTest: false }),
  );
  line.name = "finding-span";
  line.frustumCulled = false;
  line.renderOrder = 20;
  line.raycast = () => undefined;
  const endpointMaterial = new THREE.MeshBasicMaterial({
    color,
    transparent: true,
    opacity: 0.62,
    depthTest: false,
    depthWrite: false,
  });
  for (const name of ["finding-endpoint-a", "finding-endpoint-b"]) {
    const marker = new THREE.Mesh(new THREE.SphereGeometry(0.3, 12, 8), endpointMaterial);
    marker.name = name;
    marker.renderOrder = 21;
    marker.raycast = () => undefined;
    group.add(marker);
  }
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(
      kind === "collision" ? 0.58 : kind === "proximity" ? 0.36 : 0.43,
      0.09,
      7,
      20,
    ),
    new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.68,
      depthTest: false,
      depthWrite: false,
    }),
  );
  ring.name = "finding-center-ring";
  ring.renderOrder = 22;
  ring.raycast = () => undefined;
  group.add(line, ring);
  root.add(group);
  return group;
}

function findingRoot(scene: PoseScene): THREE.Group {
  const existing = scene.scene.getObjectByName(IPR_NAME) as THREE.Group | null;
  const root = existing ?? new THREE.Group();
  if (!existing) {
    root.name = IPR_NAME;
    scene.scene.add(root);
  }
  return root;
}

function syncFindingOverlay(
  scene: PoseScene,
  root: THREE.Group,
  finding: DemoIprMark,
): string | null {
  const left = scene.toothMesh(finding.a);
  const right = scene.toothMesh(finding.b);
  if (!left || !right || !isObjectVisible(left) || !isObjectVisible(right)) return null;
  const pair = pairSurface(left, right);
  if (!pair) return null;
  const kind = finding.kind ?? "contact";
  const key = `${kind}|${finding.id}`;
  const group = ensureFindingGroup(root, key, kind);
  const line = group.getObjectByName("finding-span") as THREE.Line;
  const linePositions = line.geometry.getAttribute("position") as THREE.BufferAttribute;
  linePositions.setXYZ(0, pair.pointA.x, pair.pointA.y, pair.pointA.z);
  linePositions.setXYZ(1, pair.pointB.x, pair.pointB.y, pair.pointB.z);
  linePositions.needsUpdate = true;
  line.geometry.computeBoundingSphere();
  group.getObjectByName("finding-endpoint-a")!.position.copy(pair.pointA);
  group.getObjectByName("finding-endpoint-b")!.position.copy(pair.pointB);
  const center = pair.pointA.clone().add(pair.pointB).multiplyScalar(0.5);
  const ring = group.getObjectByName("finding-center-ring")!;
  ring.position.copy(center);
  const badgeText = findingBadgeText(kind, finding.measurementMm ?? pair.distanceMm);
  const direction = pair.pointB.clone().sub(pair.pointA);
  if (direction.lengthSq() > 1e-10) {
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), direction.normalize());
  }
  group.userData = {
    findingKey: key,
    findingKind: kind,
    findingA: finding.a,
    findingB: finding.b,
    findingLabel: finding.label,
    findingValueMm: finding.measurementMm ?? pair.distanceMm,
    findingOrigin: finding.origin ?? "validator",
    findingBadgeText: badgeText,
  };
  return key;
}

function removeStaleFindingOverlays(root: THREE.Group, liveKeys: ReadonlySet<string>): number {
  for (const stale of [...root.children]) {
    if (liveKeys.has(String(stale.userData.findingKey ?? ""))) continue;
    stale.removeFromParent();
    stale.traverse((object) => {
      const mesh = object as THREE.Mesh;
      mesh.geometry?.dispose?.();
      const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
      const materials = Array.isArray(material) ? material : material ? [material] : [];
      for (const entry of materials) {
        if (entry instanceof THREE.SpriteMaterial) entry.map?.dispose();
        entry.dispose();
      }
    });
  }
  root.userData.overlayCount = liveKeys.size;
  return liveKeys.size;
}

function syncFindingOverlays(scene: PoseScene, findings: readonly DemoIprMark[]): number {
  const root = findingRoot(scene);
  const liveKeys = new Set<string>();
  scene.scene.updateMatrixWorld(true);
  for (const finding of findings) {
    const key = syncFindingOverlay(scene, root, finding);
    if (key) liveKeys.add(key);
  }
  return removeStaleFindingOverlays(root, liveKeys);
}

function findAttachment(scene: PoseScene, id: string): THREE.Mesh | null {
  let found: THREE.Mesh | null = null;
  scene.scene.traverse((object) => {
    if (!found && object.userData.attachmentId === id && (object as THREE.Mesh).isMesh) {
      found = object as THREE.Mesh;
    }
  });
  return found;
}

function syncAttachments(
  scene: PoseScene,
  attachments: readonly DemoAttachment[],
  selectedId: string | null,
): number {
  const keep = new Set(attachments.map((item) => item.id));
  const stale: THREE.Mesh[] = [];
  scene.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (
      mesh.isMesh &&
      typeof mesh.userData.attachmentId === "string" &&
      !keep.has(mesh.userData.attachmentId)
    ) {
      stale.push(mesh);
    }
  });
  for (const mesh of stale) {
    mesh.removeFromParent();
    mesh.traverse((object) => {
      const child = object as THREE.Mesh;
      child.geometry?.dispose?.();
      const material = child.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(material)) material.forEach((entry) => entry.dispose());
      else material?.dispose?.();
    });
  }

  for (const item of attachments) {
    const tooth = scene.toothMesh(item.toothRef);
    if (!tooth) continue;
    let mesh = findAttachment(scene, item.id);
    if (!mesh) {
      mesh = new THREE.Mesh(
        attachmentGeometry(item.shape),
        new THREE.MeshStandardMaterial({
          color: 0xc6a15a,
          roughness: 0.4,
          metalness: 0.04,
          envMapIntensity: 0.25,
        }),
      );
      mesh.name = ATTACHMENT_NAME;
      mesh.userData.attachmentId = item.id;
      mesh.userData.attachmentShape = item.shape;
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(mesh.geometry, 25),
        new THREE.LineBasicMaterial({ color: 0xf4e2b8 }),
      );
      edges.name = `${ATTACHMENT_NAME}-edges`;
      edges.raycast = () => undefined;
      mesh.add(edges);
      tooth.add(mesh);
    } else if (mesh.parent !== tooth) {
      tooth.add(mesh);
    }
    if (mesh.userData.attachmentShape !== item.shape) {
      const previous = mesh.geometry;
      const next = attachmentGeometry(item.shape);
      mesh.geometry = next;
      previous.dispose();
      const edges = mesh.children.find((child) => child.name === `${ATTACHMENT_NAME}-edges`) as
        THREE.LineSegments | undefined;
      if (edges) {
        edges.geometry.dispose();
        edges.geometry = new THREE.EdgesGeometry(next, 25);
      }
      mesh.userData.attachmentShape = item.shape;
    }
    if (item.position) mesh.position.fromArray(item.position);
    else {
      const surface = surfacePointForCamera(tooth, scene.camera);
      mesh.position.copy(surface.point).add(new THREE.Vector3(...item.offset));
    }
    if (item.quaternion)
      mesh.quaternion.set(
        item.quaternion[0],
        item.quaternion[1],
        item.quaternion[2],
        item.quaternion[3],
      );
    else {
      const surface = surfacePointForCamera(tooth, scene.camera);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), surface.normal);
      mesh.rotateZ((item.turnDeg * Math.PI) / 180);
    }
    mesh.scale.fromArray(item.scale ?? [1, 1, 1]);
    const material = mesh.material as THREE.MeshStandardMaterial;
    material.color.setHex(item.id === selectedId ? 0xf1d28a : 0xc6a15a);
    material.emissive.setHex(item.id === selectedId ? 0x513e18 : 0x000000);
    mesh.updateMatrix();
  }
  return attachments.length;
}

export function syncDemoOverlays(
  scene: PoseScene,
  ipr: readonly DemoIprMark[],
  attachments: readonly DemoAttachment[],
  selectedAttachmentId: string | null = null,
): number {
  const findings = syncFindingOverlays(scene, ipr);
  const attachmentCount = syncAttachments(scene, attachments, selectedAttachmentId);
  scene.requestRender();
  return findings + attachmentCount;
}

/** Update scan markers progressively so dense validator results do not block viewer input. */
export function scheduleDemoOverlays(
  scene: PoseScene,
  findings: readonly DemoIprMark[],
  attachments: readonly DemoAttachment[],
  selectedAttachmentId: string | null = null,
): () => void {
  pendingOverlayJobs.get(scene)?.();
  syncAttachments(scene, attachments, selectedAttachmentId);
  const root = findingRoot(scene);
  const liveKeys = new Set<string>();
  scene.scene.updateMatrixWorld(true);
  let index = 0;
  let frame = 0;
  let cancelled = false;
  const cancel = () => {
    cancelled = true;
    if (frame) cancelAnimationFrame(frame);
    if (pendingOverlayJobs.get(scene) === cancel) pendingOverlayJobs.delete(scene);
  };
  pendingOverlayJobs.set(scene, cancel);

  const updateBatch = () => {
    if (cancelled) return;
    const batchEnd = Math.min(index + 4, findings.length);
    for (; index < batchEnd; index += 1) {
      const key = syncFindingOverlay(scene, root, findings[index]!);
      if (key) liveKeys.add(key);
    }
    if (batchEnd > 0) scene.requestRender();
    if (index < findings.length) {
      frame = requestAnimationFrame(updateBatch);
      return;
    }
    removeStaleFindingOverlays(root, liveKeys);
    if (!findings.length) scene.requestRender();
    if (pendingOverlayJobs.get(scene) === cancel) pendingOverlayJobs.delete(scene);
  };
  frame = requestAnimationFrame(updateBatch);
  return cancel;
}
