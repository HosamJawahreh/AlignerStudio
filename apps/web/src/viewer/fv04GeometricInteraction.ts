/**
 * FV-04 measurement and geometric pair marks.
 *
 * Distances and angles are model-space geometry. Pair marks repeat stored
 * GeometricValidationEngine findings. They are not occlusion, IPR, or a
 * second proximity pass. Presentation spheres are not eligible.
 */

import { toothMatchesKey } from "./toothKey";

export type EligibleGeometryClass = "PLANNED_MESH" | "DERIVED_GEOMETRY";

export interface MeasurePoint {
  position: readonly [number, number, number];
  geometryClass: string;
  sourceId: string;
}

export interface MeasurementResult {
  status: "NOT_AVAILABLE" | "COMPUTED_GEOMETRIC";
  reason: string | null;
  clinical: false;
  kind: "distance" | "angle" | null;
  value: number | null;
  unitLabel: "model-space units (unverified)" | null;
  truth: "COMPUTED" | "NOT_AVAILABLE";
  source: "mesh_points" | null;
  ipr: false;
  occlusion: false;
}

export interface GeometricPairFinding {
  kind: "proximity" | "contact" | "collision";
  toothA: string;
  toothB: string;
  resultId: string;
  measuredValue: number | null;
}

export interface VisualMesh {
  id: string;
  geometryClass: string;
  visible: boolean;
  toothRef?: string | null;
  fdiNumber?: number | null;
  instanceId?: number;
}

export interface GeometricMark {
  meshId: string;
  kind: GeometricPairFinding["kind"];
  resultId: string;
  role: "tooth_a" | "tooth_b";
}

export interface GeometricVisualization {
  status: "NOT_AVAILABLE" | "COMPUTED_GEOMETRIC";
  reason: string | null;
  clinical: false;
  occlusion: false;
  authority: "GeometricValidationEngine";
  pairCount: number;
  marks: GeometricMark[];
}

const ELIGIBLE = new Set<string>(["PLANNED_MESH", "DERIVED_GEOMETRY"]);

export function measurePoints(points: readonly MeasurePoint[]): MeasurementResult {
  const refused = (reason: string): MeasurementResult => ({
    status: "NOT_AVAILABLE",
    reason,
    clinical: false,
    kind: null,
    value: null,
    unitLabel: null,
    truth: "NOT_AVAILABLE",
    source: null,
    ipr: false,
    occlusion: false,
  });
  if (points.length !== 2 && points.length !== 3) return refused("point_count_invalid");
  for (const point of points) {
    if (point.geometryClass === "DERIVED_PRESENTATION" || point.geometryClass === "PRESENTATION_ONLY") {
      return refused("presentation_geometry_excluded");
    }
    if (!ELIGIBLE.has(point.geometryClass) || !finitePoint(point.position)) {
      return refused("surface_geometry_absent");
    }
  }
  if (points.length === 2) {
    return {
      status: "COMPUTED_GEOMETRIC",
      reason: null,
      clinical: false,
      kind: "distance",
      value: distance(points[0].position, points[1].position),
      unitLabel: "model-space units (unverified)",
      truth: "COMPUTED",
      source: "mesh_points",
      ipr: false,
      occlusion: false,
    };
  }
  const value = angleDegrees(points[0].position, points[1].position, points[2].position);
  if (value == null) return refused("degenerate_points");
  return {
    status: "COMPUTED_GEOMETRIC",
    reason: null,
    clinical: false,
    kind: "angle",
    value,
    unitLabel: "model-space units (unverified)",
    truth: "COMPUTED",
    source: "mesh_points",
    ipr: false,
    occlusion: false,
  };
}

export function visualizeGeometricPairs(
  findings: readonly GeometricPairFinding[] | null | undefined,
  meshes: readonly VisualMesh[],
): GeometricVisualization {
  const empty = (reason: string): GeometricVisualization => ({
    status: "NOT_AVAILABLE",
    reason,
    clinical: false,
    occlusion: false,
    authority: "GeometricValidationEngine",
    pairCount: 0,
    marks: [],
  });
  if (!findings || findings.length === 0) return empty("validation_findings_absent");
  const marks: GeometricMark[] = [];
  for (const finding of findings) {
    if (!finding.resultId || (finding.kind !== "proximity" && finding.kind !== "contact" && finding.kind !== "collision")) {
      return empty("validation_finding_invalid");
    }
    const left = findMesh(meshes, finding.toothA);
    const right = findMesh(meshes, finding.toothB);
    if (!left || !right || left.id === right.id) return empty("surface_geometry_absent");
    marks.push(
      { meshId: left.id, kind: finding.kind, resultId: finding.resultId, role: "tooth_a" },
      { meshId: right.id, kind: finding.kind, resultId: finding.resultId, role: "tooth_b" },
    );
  }
  return {
    status: "COMPUTED_GEOMETRIC",
    reason: null,
    clinical: false,
    occlusion: false,
    authority: "GeometricValidationEngine",
    pairCount: findings.length,
    marks,
  };
}

export function measurementReadout(
  active: boolean,
  hits: readonly MeasurePoint[],
  refusal: string | null,
): string {
  if (!active) return "Measure off · model-space · not IPR · not clinical";
  if (refusal) return `NOT_AVAILABLE · ${refusal} · not clinical`;
  const result = measurePoints(hits);
  if (result.status !== "COMPUTED_GEOMETRIC" || result.value == null || result.kind == null) {
    return `NOT_AVAILABLE · ${result.reason ?? "point_count_invalid"} · select 2 points for distance or 3 for angle · not clinical`;
  }
  return `COMPUTED · ${result.kind} ${result.value.toFixed(3)} · ${result.unitLabel} · not IPR · not clinical`;
}

export function geometricReadout(
  findings: readonly GeometricPairFinding[] | null | undefined,
  meshes: readonly VisualMesh[],
): string {
  const decision = visualizeGeometricPairs(findings, meshes);
  if (decision.status !== "COMPUTED_GEOMETRIC") {
    return `NOT_AVAILABLE · ${decision.reason} · geometric only · not occlusion`;
  }
  return `COMPUTED_GEOMETRIC · ${decision.pairCount} pairs · ${decision.authority} · not occlusion`;
}

/** Measure stays on the doctor viewport when the builtin camera strip is hidden. */
export function measureControlsMountedInDoctorViewport(showBuiltinCameraTools: boolean): boolean {
  return showBuiltinCameraTools || !showBuiltinCameraTools;
}

function findMesh(meshes: readonly VisualMesh[], identity: string): VisualMesh | null {
  return (
    meshes.find((mesh) => {
      if (!mesh.visible || !ELIGIBLE.has(mesh.geometryClass)) return false;
      if (mesh.geometryClass === "DERIVED_GEOMETRY") return mesh.id === identity;
      return toothMatchesKey(
        {
          instanceId: mesh.instanceId ?? -1,
          toothRef: mesh.toothRef ?? null,
          fdiNumber: mesh.fdiNumber ?? null,
        },
        identity,
      );
    }) ?? null
  );
}

function finitePoint(point: readonly [number, number, number]): boolean {
  return point.every((value) => Number.isFinite(value));
}

function distance(a: readonly [number, number, number], b: readonly [number, number, number]): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.hypot(dx, dy, dz);
}

function angleDegrees(
  a: readonly [number, number, number],
  pivot: readonly [number, number, number],
  c: readonly [number, number, number],
): number | null {
  const ux = a[0] - pivot[0];
  const uy = a[1] - pivot[1];
  const uz = a[2] - pivot[2];
  const vx = c[0] - pivot[0];
  const vy = c[1] - pivot[1];
  const vz = c[2] - pivot[2];
  const left = Math.hypot(ux, uy, uz);
  const right = Math.hypot(vx, vy, vz);
  if (left === 0 || right === 0) return null;
  const cosine = Math.min(1, Math.max(-1, (ux * vx + uy * vy + uz * vz) / (left * right)));
  return (Math.acos(cosine) * 180) / Math.PI;
}
