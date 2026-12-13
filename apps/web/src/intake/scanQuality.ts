import type { IntakeArtifact } from "@alignerstudio/contracts";

export function shortHash(value?: string | null): string {
  if (!value) return "pending";
  return value.slice(0, 12);
}

/** Doctor-facing note for the analysis step. Acceptance is the technical gate. */
export function segmentationInputNote(intake: IntakeArtifact | null | undefined): string {
  const future = intake?.preparation?.future_segmentation_input;
  const source = shortHash(intake?.sha256 ?? future?.source_sha256);
  const preparedHash = future?.prepared_sha256;
  if (future?.uses_prepared_mesh && preparedHash) {
    return `Analysis uses the prepared mesh ${shortHash(preparedHash)}. Original source ${source} is unchanged. The derived hash is not the source hash. Clinical readiness is not established.`;
  }
  const active = intake?.preparation?.active?.output_sha256;
  if (active) {
    return `A prepared mesh ${shortHash(active)} exists and becomes the analysis input after acceptance. Original source ${source} stays the source. Clinical readiness is not established.`;
  }
  return "Analysis has no prepared mesh yet. The original source is not a segmentation result. Clinical readiness is not established.";
}
