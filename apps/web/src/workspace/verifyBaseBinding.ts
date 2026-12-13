/**
 * Verify composition B — hydrate the R14.3 Product Extrude presentation base in the
 * SOURCE (tooth-instance) frame. Independent of any in-session Extrude: works after reload.
 */

import { preparationHasProductBase } from "./verifyPresentationComposition";

export type VerifyBaseArch = "upper" | "lower";
export type VerifyBaseBuffers = Partial<Record<VerifyBaseArch, ArrayBuffer>>;

export interface VerifyBaseApi {
  downloadVerifyPresentationBase(caseId: string, arch: VerifyBaseArch): Promise<ArrayBuffer | null>;
}

type PreparationLike = Parameters<typeof preparationHasProductBase>[0];

/** Arches whose stored preparation chain ends in an R14.3 Product Extrude. */
export function archesWithProductBase(
  preparations: Record<VerifyBaseArch, PreparationLike>,
): VerifyBaseArch[] {
  return (["upper", "lower"] as const).filter((arch) => preparationHasProductBase(preparations[arch]));
}

/**
 * Fetch the source-frame base for every eligible arch that is not yet loaded.
 * A failed or non-R14 response leaves the arch out so the observed gingiva fallback applies.
 */
export async function hydrateVerifyBases(input: {
  api: VerifyBaseApi;
  caseId: string;
  eligible: readonly VerifyBaseArch[];
  have: VerifyBaseBuffers;
}): Promise<VerifyBaseBuffers> {
  const missing = input.eligible.filter((arch) => !input.have[arch]);
  const loaded: VerifyBaseBuffers = {};
  await Promise.all(
    missing.map(async (arch) => {
      try {
        const buffer = await input.api.downloadVerifyPresentationBase(input.caseId, arch);
        if (buffer && buffer.byteLength > 0) loaded[arch] = buffer;
      } catch {
        // Observed gingiva stays the honest per-arch fallback.
      }
    }),
  );
  return loaded;
}
