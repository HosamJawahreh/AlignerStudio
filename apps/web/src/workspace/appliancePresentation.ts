/**
 * UX-5 — Appliance presentation helpers (IPR / attachment / auxiliary).
 * UI + review/staging records only. No clinical claims. No second engine.
 */

import type { ApplianceRecord, AttachmentDefinition, StagingDocument, StagingPlan } from "@alignerstudio/contracts";
import type { ReviewAttachmentSite, ReviewIPRSite, ReviewToothMesh } from "../review/types";

export type ApplianceMode = "ipr" | "attachment" | "auxiliary" | null;

/** UI amount step for +/- controls. Not a clinical maximum. */
export const IPR_UI_AMOUNT_STEP = 0.1;

export const AUXILIARY_TYPES = [
  "button",
  "hook",
  "bite_stop",
  "ramp",
  "precision_cut",
  "negative_feature",
  "pontic_placeholder",
] as const;

export type AuxiliaryType = (typeof AUXILIARY_TYPES)[number];

export function activeStagingPlan(document: StagingDocument | null | undefined): StagingPlan | null {
  if (!document?.stagings?.length) return null;
  return (
    document.stagings.find((item) => item.staging_id === document.active_staging_id) ??
    document.stagings[0] ??
    null
  );
}

export function attachmentLibraryFromPlan(plan: StagingPlan | null): AttachmentDefinition[] {
  return plan?.attachment_library ?? [];
}

export function clinicalEfficacyLabel(def: AttachmentDefinition | null | undefined): string {
  return def?.clinical_efficacy ?? "NOT_AVAILABLE";
}

export function manufacturingReadyLabel(def: AttachmentDefinition | null | undefined): string {
  if (def?.manufacturing_ready === true) return "true";
  return "false";
}

export function clampIprAmountUi(amount: number): number {
  if (!Number.isFinite(amount) || amount < 0) return 0;
  return Math.round(amount * 100) / 100;
}

export function nextIprAmount(current: number | null | undefined, direction: 1 | -1): number {
  const base = current == null || !Number.isFinite(current) ? 0 : current;
  return clampIprAmountUi(base + direction * IPR_UI_AMOUNT_STEP);
}

export interface ToothApplianceCounts {
  toothRef: string;
  ipr: number;
  attachment: number;
  auxiliary: number;
}

export function buildToothApplianceCounts(options: {
  teeth: readonly ReviewToothMesh[];
  iprSites: readonly ReviewIPRSite[];
  attachmentSites: readonly ReviewAttachmentSite[];
  plan: StagingPlan | null;
}): ToothApplianceCounts[] {
  const { teeth, iprSites, attachmentSites, plan } = options;
  return teeth.map((tooth) => {
    const ref = tooth.toothRef ?? `instance:${tooth.instanceId}`;
    const instanceKeys = new Set(
      [ref, String(tooth.instanceId), tooth.fdiNumber != null ? String(tooth.fdiNumber) : null].filter(
        Boolean,
      ) as string[],
    );
    const iprFromSites = iprSites.filter(
      (site) =>
        matchesSiteTooth(site.toothRefA, site.toothA, instanceKeys) ||
        matchesSiteTooth(site.toothRefB, site.toothB, instanceKeys),
    ).length;
    const attFromSites = attachmentSites.filter((site) =>
      matchesSiteTooth(site.toothRef, site.toothNumber, instanceKeys),
    ).length;
    const iprFromRecords = (plan?.ipr_records ?? []).filter((record) =>
      (record.affected_instances ?? []).some((id) => instanceKeys.has(String(id))),
    ).length;
    const attFromRecords = (plan?.attachment_records ?? []).filter((record) =>
      instanceKeys.has(String(record.instance_id ?? "")),
    ).length;
    const auxFromRecords = (plan?.auxiliary_records ?? []).filter((record) =>
      instanceKeys.has(String(record.instance_id ?? "")),
    ).length;
    return {
      toothRef: ref,
      ipr: iprFromSites + iprFromRecords,
      attachment: attFromSites + attFromRecords,
      auxiliary: auxFromRecords,
    };
  });
}

function matchesSiteTooth(
  toothRef: string | null | undefined,
  identity: number | string | null | undefined,
  keys: Set<string>,
): boolean {
  if (toothRef && keys.has(toothRef)) return true;
  if (identity != null && keys.has(String(identity))) return true;
  return false;
}

export function findIprSiteForStage(
  sites: readonly ReviewIPRSite[],
  stageIndex: number,
): ReviewIPRSite | null {
  return sites.find((site) => site.stage === stageIndex) ?? null;
}

export function findAttachmentSiteForStage(
  sites: readonly ReviewAttachmentSite[],
  stageIndex: number,
): ReviewAttachmentSite | null {
  return sites.find((site) => site.stage === stageIndex) ?? null;
}

export function iprRecordStale(record: ApplianceRecord | null | undefined): boolean {
  return Boolean(record?.stale);
}

export function auxiliaryGeometryState(record: ApplianceRecord | null | undefined): string {
  return record?.availability ?? record?.derived_geometry?.truth_state ?? "NOT_AVAILABLE";
}

export function applianceTruthNotes(): {
  clinicalIprLimit: "NOT_AVAILABLE";
  clinicalEfficacy: "NOT_AVAILABLE";
  manufacturingReady: false;
  auxiliaryGeometry: "NOT_AVAILABLE";
} {
  return {
    clinicalIprLimit: "NOT_AVAILABLE",
    clinicalEfficacy: "NOT_AVAILABLE",
    manufacturingReady: false,
    auxiliaryGeometry: "NOT_AVAILABLE",
  };
}
