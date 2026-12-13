/**
 * Derived tooth identity (FDI resolver result) as the Doctor workflow consumes it.
 *
 * The server derives identity once per segmentation run and binds it to the scan SHA, the resolver
 * version and the run completion time. Only a VERIFIED identity carries a displayable FDI number;
 * REQUIRES_REVIEW keeps its candidate private and NOT_AVAILABLE has none. An instance id is never
 * turned into a tooth number here.
 */

export type ToothIdentityState = "verified" | "requires_review" | "not_available";

export interface ToothIdentityRecordPayload {
  tooth_instance_id: string;
  arch: string;
  fdi_candidate: number | null;
  identity_state: string;
  identity_score?: number;
  evidence?: readonly string[];
  evidence_sources?: readonly string[];
  reasons?: readonly string[];
}

export interface MissingToothCandidatePayload {
  fdi_candidate: number;
  status: "likely_missing" | "uncertain" | "duplicate_or_ambiguous";
  evidence: readonly string[];
  reasons: readonly string[];
  /** Engineering DP cost margin; not a probability or clinical confidence. */
  alignment_cost_delta?: number | null;
}

export interface ArchIdentityPayload {
  state: "derived" | "not_available" | string;
  arch: string;
  resolver_version?: string;
  source_mesh_sha256?: string | null;
  segmentation_completed_at?: string | null;
  reason?: string;
  records?: readonly ToothIdentityRecordPayload[];
  missing_candidates?: readonly MissingToothCandidatePayload[];
  /** SHA-256 of the persisted identity artifact; the rebuild is bound to it. */
  artifact_sha256?: string | null;
}

export interface ResolvedToothIdentity {
  toothRef: string;
  arch: "upper" | "lower";
  state: ToothIdentityState;
  /** FDI number only when the identity is VERIFIED; null otherwise. */
  displayableFdi: number | null;
  reasons: readonly string[];
}

export interface CaseToothIdentity {
  /** Segmentation identity (scan key) these records belong to. */
  key: string;
  byArch: Record<"upper" | "lower", ArchIdentityPayload>;
}

const QUADRANTS: Record<"upper" | "lower", readonly number[]> = { upper: [1, 2], lower: [3, 4] };

function normalizedState(value: string): ToothIdentityState {
  return value === "verified" || value === "requires_review" ? value : "not_available";
}

/** A permanent-dentition FDI number that belongs to the arch (11–18, 21–28 / 31–38, 41–48). */
export function isFdiForArch(fdi: number | null | undefined, arch: "upper" | "lower"): boolean {
  if (typeof fdi !== "number" || !Number.isInteger(fdi)) return false;
  const quadrant = Math.floor(fdi / 10);
  const position = fdi % 10;
  return QUADRANTS[arch].includes(quadrant) && position >= 1 && position <= 8;
}

export function displayableFdi(
  record: ToothIdentityRecordPayload,
  arch: "upper" | "lower",
): number | null {
  if (normalizedState(record.identity_state) !== "verified") return null;
  return isFdiForArch(record.fdi_candidate, arch) ? record.fdi_candidate : null;
}

/**
 * The arch identity is usable by the workflow: derived by the resolver for this arch and bound to
 * a persisted artifact. Individual teeth may still be REQUIRES_REVIEW or NOT_AVAILABLE.
 */
export function archIdentityDerived(
  payload: ArchIdentityPayload | null | undefined,
  arch: "upper" | "lower",
): boolean {
  return Boolean(
    payload &&
      payload.state === "derived" &&
      payload.arch === arch &&
      payload.artifact_sha256 &&
      Array.isArray(payload.records),
  );
}

export function resolvedIdentities(identity: CaseToothIdentity | null): Map<string, ResolvedToothIdentity> {
  const out = new Map<string, ResolvedToothIdentity>();
  if (!identity) return out;
  for (const arch of ["upper", "lower"] as const) {
    const payload = identity.byArch[arch];
    if (!archIdentityDerived(payload, arch)) continue;
    for (const record of payload.records ?? []) {
      if (!record.tooth_instance_id.startsWith(`${arch}:`)) continue;
      out.set(record.tooth_instance_id, {
        toothRef: record.tooth_instance_id,
        arch,
        state: normalizedState(record.identity_state),
        displayableFdi: displayableFdi(record, arch),
        reasons: record.reasons ?? [],
      });
    }
  }
  return out;
}

export function identityCounts(identity: CaseToothIdentity | null): Record<ToothIdentityState, number> {
  const counts: Record<ToothIdentityState, number> = { verified: 0, requires_review: 0, not_available: 0 };
  for (const entry of resolvedIdentities(identity).values()) counts[entry.state] += 1;
  return counts;
}
