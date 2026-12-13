import type { ToothRef, ToothView } from "./types";
import type { ValidationView } from "./validationStatus";

export interface IprFindingEvidence {
  key: string;
  revisionId: string;
  stagingId: string;
  stageId: string;
  stageIndex: number;
  kind: "contact" | "proximity" | "collision";
  toothA: ToothRef;
  toothB: ToothRef;
  toothALabel: string | null;
  toothBLabel: string | null;
  sourceGeometryBindingA: string | null;
  sourceGeometryBindingB: string | null;
  measuredValueMm: number | null;
  source: "automated_validation";
  navigable: boolean;
}

export interface IprAnalysisModel {
  state: "current" | "outdated" | "unavailable";
  revisionId: string | null;
  stagingId: string | null;
  evidence: IprFindingEvidence[];
}

/**
 * Build a read-only contact/collision evidence view from the current-revision validator output.
 * Validator measurements are not IPR amounts; this intentionally computes no reduction value.
 */
export function iprAnalysisModel(
  view: ValidationView,
  teeth: readonly Pick<ToothView, "tooth_ref" | "accepted_fdi" | "requires_review" | "crown_binding_sha256">[],
): IprAnalysisModel {
  if (view.state !== "current" || !view.versionId || !view.stagingId) {
    return {
      state: view.state === "stale" || view.state === "mismatch" ? "outdated" : "unavailable",
      revisionId: view.headVersionId,
      stagingId: view.headStagingId,
      evidence: [],
    };
  }
  if (view.versionId !== view.headVersionId || view.stagingId !== view.headStagingId) {
    return { state: "outdated", revisionId: view.headVersionId, stagingId: view.headStagingId, evidence: [] };
  }
  const byRef = new Map(teeth.map((tooth) => [tooth.tooth_ref, tooth]));
  const evidence: IprFindingEvidence[] = [];
  for (const stage of view.stages) {
    for (const finding of stage.findings) {
      const toothA = byRef.get(finding.toothA);
      const toothB = byRef.get(finding.toothB);
      const hasVerifiedPair = Boolean(
        toothA && toothB &&
        toothA.accepted_fdi !== null && toothB.accepted_fdi !== null &&
        !toothA.requires_review && !toothB.requires_review,
      );
      evidence.push({
        key: `${stage.stageId}|${finding.kind}|${[finding.toothA, finding.toothB].sort().join("|")}`,
        revisionId: view.versionId,
        stagingId: view.stagingId,
        stageId: stage.stageId,
        stageIndex: stage.index,
        kind: finding.kind,
        toothA: finding.toothA,
        toothB: finding.toothB,
        toothALabel: hasVerifiedPair ? String(toothA!.accepted_fdi) : null,
        toothBLabel: hasVerifiedPair ? String(toothB!.accepted_fdi) : null,
        sourceGeometryBindingA: hasVerifiedPair ? toothA!.crown_binding_sha256 : null,
        sourceGeometryBindingB: hasVerifiedPair ? toothB!.crown_binding_sha256 : null,
        measuredValueMm: finding.value,
        source: "automated_validation",
        navigable: hasVerifiedPair,
      });
    }
  }
  return { state: "current", revisionId: view.versionId, stagingId: view.stagingId, evidence };
}
