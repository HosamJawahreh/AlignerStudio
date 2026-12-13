/**
 * Rebuild Scans → Verify Teeth handoff.
 *
 * Verify receives, per arch, the rebuilt scan (by SHA), its provenance and validation findings,
 * the segmentation it was built from and the derived tooth identity. Next → Verify stays closed
 * until every deterministic gate below passes for the current inputs. These are engineering gates,
 * not a clinical claim.
 */

import type { ReviewStage } from "../review/types";
import { patientGingivaReview, rebuildRecordProblem, type ReconArch, type ReconServerStatus } from "./autoReconstruction";
import {
  archIdentityDerived,
  identityCounts,
  resolvedIdentities,
  type CaseToothIdentity,
  type ToothIdentityState,
} from "./toothIdentity";

const ARCHES: readonly ReconArch[] = ["upper", "lower"];

export interface RebuiltScanEntry {
  buffer: ArrayBuffer;
  sha256: string;
  status: ReconServerStatus;
}

export interface RebuiltScans {
  /** Rebuild binding (segmentation + identity) these rebuilt scans belong to. */
  key: string;
  byArch: Partial<Record<ReconArch, RebuiltScanEntry>>;
}

export interface VerifyHandoffArch {
  arch: ReconArch;
  rebuiltMeshSha256: string;
  sourceScanSha256: string;
  segmentationArtifactSha256: string;
  identityArtifactSha256: string;
  method: string;
  methodVersion: string;
  truthClassification: "PRESENTATION_ONLY";
  validationFindings: readonly string[];
  boundedGeometryDeviation: Record<string, unknown>;
}

export interface VerifyHandoff {
  key: string;
  arches: Record<ReconArch, VerifyHandoffArch>;
  identityCounts: Record<ToothIdentityState, number>;
}

export interface VerifyHandoffInput {
  segmentationKey: string | null;
  /** The loaded segmentation belongs to `segmentationKey`. */
  segmentationCurrent: boolean;
  /** Real segmented tooth instances per arch in the loaded segmentation. */
  segmentedTeeth: Record<ReconArch, number>;
  identity: CaseToothIdentity | null;
  /** Current rebuild binding (null when segmentation or identity is not current). */
  rebuildKey: string | null;
  rebuilt: RebuiltScans | null;
}

/** First failing gate, or null when Verify may open with this handoff. */
export function verifyHandoffProblem(input: VerifyHandoffInput): string | null {
  if (!input.segmentationKey || !input.segmentationCurrent) return "segmentation_not_current";
  const identity = input.identity;
  if (!identity || identity.key !== input.segmentationKey) return "identity_not_current";
  for (const arch of ARCHES) {
    if (!archIdentityDerived(identity.byArch[arch], arch)) return "identity_not_current";
  }
  if (!input.rebuildKey || !input.rebuilt || input.rebuilt.key !== input.rebuildKey) return "rebuild_stale";
  for (const arch of ARCHES) {
    const entry = input.rebuilt.byArch[arch];
    if (!entry) return `rebuild_missing:${arch}`;
    const problem = rebuildRecordProblem({
      arch,
      status: entry.status,
      identityArtifactSha256: identity.byArch[arch].artifact_sha256 ?? null,
      meshSha256: entry.sha256,
    });
    if (problem) return `${problem}:${arch}`;
    if (entry.buffer.byteLength < 84) return `rebuild_mesh_empty:${arch}`;
    const teeth = (entry.status.provenance?.segmentation as { tooth_count?: unknown } | undefined)?.tooth_count;
    if (teeth !== input.segmentedTeeth[arch]) return `tooth_instances_changed:${arch}`;
    if (patientGingivaReview(entry.status)) continue;
    const checks = entry.status.validation?.checks ?? {};
    if (checks.rebuilt_mesh_valid !== true) return `rebuild_topology_invalid:${arch}`;
    if (checks.rebuilt_base_no_new_self_intersections !== true) return `rebuild_self_intersections:${arch}`;
    if (checks.arch_identity_matches === false) return `rebuild_wrong_arch:${arch}`;
    if (checks.segmented_teeth_preserved === false) return `tooth_instances_changed:${arch}`;
  }
  return null;
}

export function buildVerifyHandoff(input: VerifyHandoffInput): VerifyHandoff | null {
  if (verifyHandoffProblem(input) !== null) return null;
  const rebuilt = input.rebuilt!;
  const arches = {} as Record<ReconArch, VerifyHandoffArch>;
  for (const arch of ARCHES) {
    const entry = rebuilt.byArch[arch]!;
    const prov = entry.status.provenance!;
    arches[arch] = {
      arch,
      rebuiltMeshSha256: entry.sha256,
      sourceScanSha256: prov.source_scan_sha256!,
      segmentationArtifactSha256: prov.segmentation_artifact_sha256!,
      identityArtifactSha256: prov.identity_artifact_sha256!,
      method: prov.method!,
      methodVersion: prov.method_version!,
      truthClassification: "PRESENTATION_ONLY",
      validationFindings: [...(prov.validation_findings ?? [])],
      boundedGeometryDeviation: { ...(prov.bounded_geometry_deviation ?? {}) },
    };
  }
  return { key: rebuilt.key, arches, identityCounts: identityCounts(input.identity) };
}

/**
 * The Verify stage carries each tooth's resolver identity by tooth_ref. `fdiNumber` is left as
 * segmentation produced it: identity never overwrites segmentation truth.
 */
export function withResolvedIdentity(
  stage: ReviewStage | null,
  identity: CaseToothIdentity | null,
): ReviewStage | null {
  if (!stage) return stage;
  const byRef = resolvedIdentities(identity);
  if (byRef.size === 0) return stage;
  return {
    ...stage,
    teeth: stage.teeth.map((tooth) => {
      const resolved = tooth.toothRef ? byRef.get(tooth.toothRef) : undefined;
      return resolved
        ? {
            ...tooth,
            resolvedIdentity: {
              state: resolved.state,
              displayableFdi: resolved.displayableFdi,
              reasons: resolved.reasons,
            },
          }
        : tooth;
    }),
  };
}
