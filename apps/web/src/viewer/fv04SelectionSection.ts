/**
 * FV-04 box/lasso selection and one geometric cross-section.
 * Presentation geometry is not selected. The section does not edit meshes
 * and is not clinical anatomy.
 */

export interface NdcPoint {
  x: number;
  y: number;
}

export interface SelectableCentroid {
  toothKey: string;
  ndc: NdcPoint;
  presentationOnly: boolean;
  hasSurface: boolean;
}

export interface RegionSelection {
  selected: string[];
  refused: Array<{ toothKey: string; reason: string }>;
  clinical: false;
  diagnosis: false;
}

export interface SectionView {
  status: "OFF" | "NOT_AVAILABLE" | "PRESENTATION_ONLY";
  reason: string | null;
  normal: readonly [number, number, number] | null;
  constant: number | null;
  axis: "world-y";
  clinical: false;
  anatomy: false;
  truth: "PRESENTATION_ONLY";
  mutatesGeometry: false;
}

function insideBox(point: NdcPoint, start: NdcPoint, end: NdcPoint): boolean {
  const minX = Math.min(start.x, end.x);
  const maxX = Math.max(start.x, end.x);
  const minY = Math.min(start.y, end.y);
  const maxY = Math.max(start.y, end.y);
  return point.x >= minX && point.x <= maxX && point.y >= minY && point.y <= maxY;
}

function insidePolygon(point: NdcPoint, polygon: readonly NdcPoint[]): boolean {
  if (polygon.length < 3) return false;
  let inside = false;
  for (let index = 0, previous = polygon.length - 1; index < polygon.length; previous = index++) {
    const current = polygon[index];
    const prior = polygon[previous];
    const crosses =
      current.y > point.y !== prior.y > point.y &&
      point.x < ((prior.x - current.x) * (point.y - current.y)) / (prior.y - current.y) + current.x;
    if (crosses) inside = !inside;
  }
  return inside;
}

function classify(
  candidates: readonly SelectableCentroid[],
  hit: (candidate: SelectableCentroid) => boolean,
): RegionSelection {
  const selected: string[] = [];
  const refused: RegionSelection["refused"] = [];
  for (const candidate of candidates) {
    if (!hit(candidate)) continue;
    if (candidate.presentationOnly) {
      refused.push({ toothKey: candidate.toothKey, reason: "presentation_geometry_excluded" });
      continue;
    }
    if (!candidate.hasSurface) {
      refused.push({ toothKey: candidate.toothKey, reason: "surface_geometry_absent" });
      continue;
    }
    if (!selected.includes(candidate.toothKey)) selected.push(candidate.toothKey);
  }
  return { selected, refused, clinical: false, diagnosis: false };
}

export function boxSelect(
  start: NdcPoint,
  end: NdcPoint,
  candidates: readonly SelectableCentroid[],
): RegionSelection {
  return classify(candidates, (candidate) => insideBox(candidate.ndc, start, end));
}

export function lassoSelect(
  polygon: readonly NdcPoint[],
  candidates: readonly SelectableCentroid[],
): RegionSelection {
  return classify(candidates, (candidate) => insidePolygon(candidate.ndc, polygon));
}

export function sectionView(input: { enabled: boolean; offset: number; eligibleCount: number }): SectionView {
  const base = {
    axis: "world-y" as const,
    clinical: false as const,
    anatomy: false as const,
    truth: "PRESENTATION_ONLY" as const,
    mutatesGeometry: false as const,
  };
  if (!input.enabled) {
    return { ...base, status: "OFF", reason: null, normal: null, constant: null };
  }
  if (input.eligibleCount <= 0) {
    return {
      ...base,
      status: "NOT_AVAILABLE",
      reason: "surface_geometry_absent",
      normal: null,
      constant: null,
    };
  }
  return {
    ...base,
    status: "PRESENTATION_ONLY",
    reason: null,
    normal: [0, 1, 0],
    constant: -input.offset,
  };
}

export function sectionReadout(view: SectionView): string {
  if (view.status === "OFF") return "Section off · world Y · not anatomy · not clinical";
  if (view.status === "NOT_AVAILABLE") {
    return `NOT_AVAILABLE · ${view.reason} · not anatomy · not clinical`;
  }
  return `PRESENTATION_ONLY · world Y · constant ${view.constant?.toFixed(3)} · not anatomy · not clinical`;
}

export function regionReadout(mode: "box" | "lasso", result: RegionSelection): string {
  const refused = result.refused.length > 0 ? ` · refused ${result.refused.length}` : "";
  return `${mode} · ${result.selected.length} teeth${refused} · not a diagnosis`;
}
