/**
 * UX-2R v7/v8 — PRESENTATION_ONLY cervical boundary curve rendering.
 * Does not mutate source geometry or clinical labels.
 *
 * v8 Doctor Mode: flat CAD Line2 border (no tube glow).
 * V7 tube remains available as fallback / Technical Mode diagnostic.
 */

import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";

export interface CervicalBoundaryChain {
  instanceId: number;
  kind: "tooth_gingiva" | "tooth_tooth" | string;
  closed: boolean;
  points: Array<[number, number, number] | number[]>;
}

export interface CervicalBoundaryCurvePackage {
  segmentationBoundaryCurveVersion?: string;
  harmonicCervicalFieldVersion?: string;
  truthState?: string;
  artifactLayer?: string;
  method?: string;
  sourceSha?: string;
  labelHash?: string;
  rendererStyle?: "cad_line" | "tube" | string;
  chains: CervicalBoundaryChain[];
}

const DOCTOR_COLOR = new THREE.Color(0xa88978);
const SELECTED_COLOR = new THREE.Color(0xc4a86e);
const TECH_COLOR = new THREE.Color(0xb86a3a);

export type CervicalRendererStyle = "cad_line" | "tube";

function chainPoints(chain: CervicalBoundaryChain): THREE.Vector3[] {
  const pts = chain.points.map((p) => new THREE.Vector3(Number(p[0]), Number(p[1]), Number(p[2])));
  if (chain.closed && pts.length > 2) {
    pts.push(pts[0]!.clone());
  }
  return pts;
}

function resolveStyle(
  curves: CervicalBoundaryCurvePackage | null | undefined,
  options?: { rendererStyle?: CervicalRendererStyle; technical?: boolean },
): CervicalRendererStyle {
  if (options?.rendererStyle) return options.rendererStyle;
  if (curves?.rendererStyle === "tube") return "tube";
  if (curves?.rendererStyle === "cad_line") return "cad_line";
  // Technical mode may keep tube diagnostics; Doctor Mode prefers CAD line.
  if (options?.technical) return "tube";
  return "cad_line";
}

function buildCadLine(
  pts: THREE.Vector3[],
  color: THREE.Color,
  opts: { emphasized: boolean; technical: boolean; instanceId: number },
): THREE.Object3D {
  const { emphasized, technical, instanceId } = opts;
  const positions: number[] = [];
  for (const p of pts) {
    positions.push(p.x, p.y, p.z);
  }
  const geo = new LineGeometry();
  geo.setPositions(positions);
  const mat = new LineMaterial({
    color: color.getHex(),
    linewidth: technical ? 1.6 : emphasized ? 2.8 : 1.7,
    worldUnits: false,
    transparent: true,
    opacity: technical ? 0.92 : emphasized ? 0.96 : 0.9,
    depthTest: true,
    depthWrite: false,
    alphaToCoverage: true,
    toneMapped: true,
  });
  // Default resolution; StageViewer may refresh via userData.refreshResolution.
  mat.resolution.set(1600, 1000);
  const line = new Line2(geo, mat);
  line.computeLineDistances();
  line.renderOrder = 6;
  line.userData.role = "cervical-boundary-cad-line";
  line.userData.instanceId = instanceId;
  line.userData.presentationOnly = true;
  line.userData.refreshResolution = (w: number, h: number) => {
    mat.resolution.set(w, h);
  };
  return line;
}

function buildTubeRibbon(
  pts: THREE.Vector3[],
  color: THREE.Color,
  opts: { radius: number; technical: boolean; emphasized: boolean; instanceId: number },
): THREE.Object3D {
  const { radius, technical, emphasized, instanceId } = opts;
  try {
    const lifted = pts.map((p, i) => {
      const prev = pts[Math.max(0, i - 1)]!;
      const next = pts[Math.min(pts.length - 1, i + 1)]!;
      const tangent = next.clone().sub(prev).normalize();
      const up = new THREE.Vector3(0, 1, 0);
      const side = new THREE.Vector3().crossVectors(tangent, up);
      if (side.lengthSq() < 1e-8) side.set(1, 0, 0);
      side.normalize();
      const n = new THREE.Vector3().crossVectors(side, tangent).normalize();
      return p.clone().addScaledVector(n, radius * 0.85);
    });
    const curve = new THREE.CatmullRomCurve3(lifted, false, "catmullrom", 0.12);
    const tubularSegments = Math.max(32, Math.min(480, lifted.length * 5));
    const geo = new THREE.TubeGeometry(curve, tubularSegments, radius, 6, false);
    const mat = new THREE.MeshStandardMaterial({
      color,
      roughness: 0.55,
      metalness: 0.05,
      depthTest: true,
      depthWrite: false,
      transparent: true,
      opacity: technical ? 0.9 : emphasized ? 0.95 : 0.88,
      toneMapped: true,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = 6;
    mesh.userData.role = "cervical-boundary-ribbon";
    mesh.userData.instanceId = instanceId;
    mesh.userData.presentationOnly = true;
    return mesh;
  } catch {
    const positions = new Float32Array(pts.length * 3);
    for (let i = 0; i < pts.length; i += 1) {
      positions[i * 3] = pts[i]!.x;
      positions[i * 3 + 1] = pts[i]!.y;
      positions[i * 3 + 2] = pts[i]!.z;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.LineBasicMaterial({
      color,
      depthTest: true,
      transparent: true,
      opacity: 0.9,
    });
    const line = new THREE.Line(geo, mat);
    line.renderOrder = 6;
    line.userData.role = "cervical-boundary-line";
    line.userData.instanceId = instanceId;
    line.userData.presentationOnly = true;
    return line;
  }
}

/** Build cervical boundary presentation (CAD line preferred; tube fallback). */
export function buildCervicalBoundaryGroup(
  curves: CervicalBoundaryCurvePackage | null | undefined,
  options?: {
    technical?: boolean;
    selectedInstanceId?: number | null;
    isolatedInstanceId?: number | null;
    hiddenInstanceIds?: ReadonlySet<number>;
    radius?: number;
    rendererStyle?: CervicalRendererStyle;
  },
): THREE.Group {
  const group = new THREE.Group();
  group.name = "cervical-boundary-presentation";
  group.userData.role = "cervical-boundary-presentation";
  group.userData.truthState = curves?.truthState ?? "PRESENTATION_ONLY";
  group.userData.geometryClass = "SEGMENTATION_BOUNDARY_CURVE";
  const style = resolveStyle(curves, options);
  group.userData.rendererStyle = style;
  if (!curves?.chains?.length) return group;

  const technical = Boolean(options?.technical);
  const selected = options?.selectedInstanceId ?? null;
  const isolated = options?.isolatedInstanceId ?? null;
  const hidden = options?.hiddenInstanceIds;
  const baseRadius = options?.radius ?? (technical ? 0.08 : 0.14);

  for (const chain of curves.chains) {
    if (chain.kind !== "tooth_gingiva") continue;
    if (hidden?.has(chain.instanceId)) continue;
    if (isolated != null && chain.instanceId !== isolated) continue;
    const pts = chainPoints(chain);
    if (pts.length < 2) continue;

    const emphasized = selected != null && chain.instanceId === selected;
    const color = technical ? TECH_COLOR : emphasized ? SELECTED_COLOR : DOCTOR_COLOR;
    const radius = emphasized ? baseRadius * 1.35 : baseRadius;

    if (style === "cad_line") {
      group.add(
        buildCadLine(pts, color, {
          emphasized,
          technical,
          instanceId: chain.instanceId,
        }),
      );
    } else {
      group.add(
        buildTubeRibbon(pts, color, {
          radius,
          technical,
          emphasized,
          instanceId: chain.instanceId,
        }),
      );
    }
  }
  return group;
}

export interface ReviewBoundaryLoop {
  /** Stable boundary identity "arch:archInstanceId". */
  key: string;
  arch: "upper" | "lower";
  points: readonly (readonly [number, number, number])[];
  color: number;
  selected: boolean;
}

/** Adjust review polylines (PRESENTATION_ONLY), coloured by review status. */
export function buildReviewBoundaryGroup(
  loops: readonly ReviewBoundaryLoop[],
  arch: "upper" | "lower",
): THREE.Group {
  const group = new THREE.Group();
  group.name = `review-boundaries-${arch}`;
  group.userData.role = "review-boundaries";
  group.userData.arch = arch;
  group.userData.truthState = "PRESENTATION_ONLY";
  for (const loop of loops) {
    if (loop.arch !== arch || loop.points.length < 2) continue;
    const pts = loop.points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    pts.push(pts[0]!.clone());
    const line = buildCadLine(pts, new THREE.Color(loop.color), {
      emphasized: loop.selected,
      technical: false,
      instanceId: -1,
    });
    if (loop.selected) {
      const material = (line as Line2).material as LineMaterial;
      material.depthTest = false;
      line.renderOrder = 8;
    }
    line.userData.role = "review-boundary";
    line.userData.boundaryKey = loop.key;
    group.add(line);
  }
  return group;
}

export function refreshCervicalBoundaryResolution(
  group: THREE.Object3D | null | undefined,
  width: number,
  height: number,
): void {
  if (!group || width <= 0 || height <= 0) return;
  group.traverse((obj) => {
    const refresh = (obj as THREE.Object3D).userData?.refreshResolution as
      | ((w: number, h: number) => void)
      | undefined;
    if (typeof refresh === "function") refresh(width, height);
  });
}

export function disposeCervicalBoundaryGroup(group: THREE.Object3D | null | undefined): void {
  if (!group) return;
  group.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
    const mat = mesh.material;
    if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
    else if (mat) mat.dispose();
  });
}
