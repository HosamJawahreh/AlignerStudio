/**
 * Verify Teeth presentation composition — presentation-only layer binding.
 * Does not invent anatomy. Does not alter clinical segmentation truth.
 */

export type VerifyCompositionId = "A_current" | "B_teeth_r14_base" | "C_teeth_r14_min_transition";

export interface VerifyCompositionSpec {
  id: VerifyCompositionId;
  label: string;
  /** Use clinical segmented tooth meshes (not remeshed presentation teeth). */
  useClinicalSegmentedTeeth: boolean;
  /** Show reconstruction-package gingiva (often noisy). */
  showReconstructionGingiva: boolean;
  /** Show R14.3 / prepared Extrude mesh as coral presentation base. */
  showPreparedPresentationBase: boolean;
  /** Show gray horseshoe presentation_base from rebuild package. */
  showRebuildHorseshoeBase: boolean;
  /** Allow ORIGINAL_SOURCE_LABELED arches. */
  showLabeledSource: boolean;
  /** Allow imported raw scan primary. */
  showRawScan: boolean;
}

/** Product bake-off definitions — geometry unchanged; visibility only. */
export const VERIFY_COMPOSITIONS: readonly VerifyCompositionSpec[] = [
  {
    id: "A_current",
    label: "Current Verify (rebuild teeth + rebuild gingiva)",
    useClinicalSegmentedTeeth: false,
    showReconstructionGingiva: true,
    showPreparedPresentationBase: false,
    showRebuildHorseshoeBase: false,
    showLabeledSource: false,
    showRawScan: false,
  },
  {
    id: "B_teeth_r14_base",
    label: "Clinical teeth + R14.3 prepared base (rebuild gingiva off)",
    useClinicalSegmentedTeeth: true,
    showReconstructionGingiva: false,
    showPreparedPresentationBase: true,
    showRebuildHorseshoeBase: false,
    showLabeledSource: false,
    showRawScan: false,
  },
  {
    id: "C_teeth_r14_min_transition",
    label: "Clinical teeth + R14.3 base + optional rebuild gingiva as transition",
    useClinicalSegmentedTeeth: true,
    showReconstructionGingiva: true,
    showPreparedPresentationBase: true,
    showRebuildHorseshoeBase: false,
    showLabeledSource: false,
    showRawScan: false,
  },
] as const;

export const DEFAULT_VERIFY_COMPOSITION: VerifyCompositionId = "B_teeth_r14_base";

export function getVerifyComposition(id: VerifyCompositionId): VerifyCompositionSpec {
  const found = VERIFY_COMPOSITIONS.find((item) => item.id === id);
  if (!found) return VERIFY_COMPOSITIONS[0]!;
  return found;
}

/**
 * Resolve which stage teeth to draw on Verify.
 * Clinical = real segmented surfaces; merged = remeshed presentation overlays.
 */
export function resolveVerifyToothStage<T>(input: {
  composition: VerifyCompositionSpec;
  clinicalStage: T | null;
  mergedPresentationStage: T | null;
}): T | null {
  if (input.composition.useClinicalSegmentedTeeth) {
    return input.clinicalStage ?? input.mergedPresentationStage;
  }
  return input.mergedPresentationStage ?? input.clinicalStage;
}

export function resolveVerifyGingivaVisibility(composition: VerifyCompositionSpec): {
  reconstructionGingiva: boolean;
  preparedPresentationBase: boolean;
  rebuildHorseshoeBase: boolean;
} {
  return {
    reconstructionGingiva: composition.showReconstructionGingiva,
    preparedPresentationBase: composition.showPreparedPresentationBase,
    rebuildHorseshoeBase: composition.showRebuildHorseshoeBase,
  };
}

export type VerifyArch = "upper" | "lower";

/**
 * Reconstruction gingiva per arch. Where an accepted prepared base exists it replaces
 * the gingiva (B) or sits under it (C); otherwise observed gingiva is the fallback so
 * Verify never drops to a synthetic envelope.
 */
export function reconstructionGingivaArches(input: {
  composition: Pick<VerifyCompositionSpec, "showPreparedPresentationBase" | "showReconstructionGingiva">;
  preparedBaseArches: ReadonlySet<VerifyArch>;
}): Record<VerifyArch, boolean> {
  const forArch = (arch: VerifyArch) =>
    !input.composition.showPreparedPresentationBase ||
    !input.preparedBaseArches.has(arch) ||
    input.composition.showReconstructionGingiva;
  return { upper: forArch("upper"), lower: forArch("lower") };
}

/**
 * Synthetic (fabricated) gingiva envelopes never appear on Verify when the prepared-base
 * composition is active; observed ("real") gingiva is the only per-arch fallback.
 */
export function verifyGingivaSourceAllowed(
  source: "real" | "synthetic",
  preparedBaseComposition: boolean,
): boolean {
  return !(preparedBaseComposition && source === "synthetic");
}

export const R14_DENTAL_BASE_ALGORITHM = "r14_dental_base_contour";

/**
 * Only an R14.3 Product Extrude output is accepted as a Verify base. The latest
 * extrude wins; legacy prototype-fan bases are rejected.
 */
export function preparationHasProductBase(
  preparation:
    | { operations?: readonly { operation?: string; algorithm?: string }[] | null }
    | null
    | undefined,
): boolean {
  const extrudes = (preparation?.operations ?? []).filter((item) => item?.operation === "extrude_base");
  return extrudes.at(-1)?.algorithm === R14_DENTAL_BASE_ALGORITHM;
}

export interface AxisBounds {
  min: readonly [number, number, number];
  max: readonly [number, number, number];
}

/**
 * Prepared meshes can live in a re-oriented preparation frame while tooth instances stay
 * in source coordinates. Accept the base only when the arch's teeth sit inside it and the
 * base footprint is not much wider than the dentition.
 */
export function preparedBaseFrameCompatible(
  teeth: AxisBounds,
  base: AxisBounds,
  toleranceMm = 1.5,
  maxFootprintGrowthMm = 20,
): boolean {
  for (let axis = 0; axis < 3; axis += 1) {
    if (teeth.min[axis]! < base.min[axis]! - toleranceMm) return false;
    if (teeth.max[axis]! > base.max[axis]! + toleranceMm) return false;
  }
  for (const axis of [0, 2]) {
    const teethExtent = teeth.max[axis]! - teeth.min[axis]!;
    const baseExtent = base.max[axis]! - base.min[axis]!;
    if (baseExtent - teethExtent > maxFootprintGrowthMm) return false;
  }
  return true;
}

/** Documented Verify layer stack for audit reports — visibility flags only. */
export interface VerifyLayerAuditEntry {
  layer: string;
  truthClass: "CLINICAL" | "PRESENTATION_ONLY" | "DERIVED_PREPARED" | "OBSERVED";
  visibleWhen: string;
}

export function verifyLayerAudit(composition: VerifyCompositionSpec): VerifyLayerAuditEntry[] {
  const entries: VerifyLayerAuditEntry[] = [
    {
      layer: composition.useClinicalSegmentedTeeth
        ? "A. Real segmented tooth surfaces"
        : "B. Reconstructed/presentation tooth surfaces",
      truthClass: composition.useClinicalSegmentedTeeth ? "CLINICAL" : "PRESENTATION_ONLY",
      visibleWhen: "Verify — primary ivory tooth layer",
    },
    {
      layer: "C. Raw/original scan",
      truthClass: "CLINICAL",
      visibleWhen: composition.showRawScan ? "Verify (should be off)" : "hidden on Verify",
    },
    {
      layer: "D. ORIGINAL_SOURCE_LABELED",
      truthClass: "PRESENTATION_ONLY",
      visibleWhen: composition.showLabeledSource ? "Verify" : "hidden on Verify",
    },
    {
      layer: "E. R14.3 prepared presentation base / gingiva",
      truthClass: "DERIVED_PREPARED",
      visibleWhen: composition.showPreparedPresentationBase
        ? "Verify — coral presentation gingiva/base"
        : "hidden",
    },
    {
      layer: "F. Reconstructed package gingiva",
      truthClass: "PRESENTATION_ONLY",
      visibleWhen: composition.showReconstructionGingiva
        ? "Verify"
        : composition.showPreparedPresentationBase
          ? "hidden; fallback for arches without a frame-compatible prepared base"
          : "hidden",
    },
    {
      layer: "G. Rebuild horseshoe presentation_base",
      truthClass: "PRESENTATION_ONLY",
      visibleWhen: composition.showRebuildHorseshoeBase ? "Verify" : "hidden",
    },
  ];
  return entries;
}
