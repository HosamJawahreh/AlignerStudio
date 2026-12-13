import type { ReviewIPRSite } from "../review/types";

export interface IprContactMark {
  siteId: string;
  pointA: readonly [number, number, number];
  pointB: readonly [number, number, number];
  source: string;
  clearance: number | null;
}

export function iprContactMarks(sites: readonly ReviewIPRSite[] | null | undefined): IprContactMark[] {
  if (!sites) return [];
  const marks: IprContactMark[] = [];
  for (const site of sites) {
    if (!site.contactPointA || !site.contactPointB) continue;
    if (site.iprSource === "NOT_AVAILABLE") continue;
    marks.push({
      siteId: site.siteId,
      pointA: site.contactPointA,
      pointB: site.contactPointB,
      source: site.iprSource ?? "COMPUTED",
      clearance: site.measuredAmount ?? site.currentDistance,
    });
  }
  return marks;
}

export function iprReadout(
  sites: readonly ReviewIPRSite[] | null | undefined,
  freshness: string | null | undefined,
): string {
  const suffix = "not a prescription · not occlusion";
  if (freshness === "stale") return `IPR · STALE · setup version changed · ${suffix}`;
  const marks = iprContactMarks(sites);
  if (marks.length === 0) return `IPR · NOT_AVAILABLE · ${suffix}`;
  const first = marks[0];
  const amount = first.clearance == null ? "unmeasured" : first.clearance.toFixed(3);
  return `IPR · ${first.source} · clearance ${amount} · ${marks.length} pair · ${suffix}`;
}
