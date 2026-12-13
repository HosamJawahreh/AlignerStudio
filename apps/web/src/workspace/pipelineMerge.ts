/**
 * Merge per-arch pipeline diagnostics into one Segment-review diagnostic.
 */

import type { PipelineDiagnostic } from "../api/client";

export function mergePipelineDiagnostics(
  upperDiagnostic: PipelineDiagnostic,
  lowerDiagnostic: PipelineDiagnostic,
): PipelineDiagnostic {
  const upperInstances = (upperDiagnostic.tooth_instances ?? []).map((tooth) => ({
    ...tooth,
    arch_instance_id: tooth.arch_instance_id ?? tooth.instance_id,
  }));
  // `instance_id` becomes a viewer display index unique across both arches. Boundary
  // identity always uses (arch, arch_instance_id), captured before this re-indexing.
  const lowerInstances = (lowerDiagnostic.tooth_instances ?? []).map((tooth) => ({
    ...tooth,
    arch_instance_id: tooth.arch_instance_id ?? tooth.instance_id,
    instance_id: tooth.instance_id + upperInstances.length,
  }));
  return {
    ...lowerDiagnostic,
    tooth_instances: [...upperInstances, ...lowerInstances],
    tooth_instance_count:
      upperDiagnostic.tooth_instance_count + lowerDiagnostic.tooth_instance_count,
    segmentation_by_arch: {
      upper: upperDiagnostic.segmentation_summary ?? null,
      lower: lowerDiagnostic.segmentation_summary ?? null,
    },
    gingiva_segmentation_by_arch: {
      upper: upperDiagnostic.gingiva_segmentation ?? null,
      lower: lowerDiagnostic.gingiva_segmentation ?? null,
    },
    identified_teeth: upperDiagnostic.identified_teeth + lowerDiagnostic.identified_teeth,
    uncertain_teeth: upperDiagnostic.uncertain_teeth + lowerDiagnostic.uncertain_teeth,
    unidentified_teeth: upperDiagnostic.unidentified_teeth + lowerDiagnostic.unidentified_teeth,
    arch_analysis_available:
      upperDiagnostic.arch_analysis_available || lowerDiagnostic.arch_analysis_available,
    arch_measurements:
      lowerDiagnostic.arch_measurements ?? upperDiagnostic.arch_measurements ?? null,
    anatomical_intelligence: mergeAnatomicalIntelligence(
      upperDiagnostic.anatomical_intelligence,
      lowerDiagnostic.anatomical_intelligence,
    ),
    duplicate_fdi_numbers: [
      ...(upperDiagnostic.duplicate_fdi_numbers ?? []),
      ...(lowerDiagnostic.duplicate_fdi_numbers ?? []),
    ],
    missing_fdi_numbers: [
      ...(upperDiagnostic.missing_fdi_numbers ?? []),
      ...(lowerDiagnostic.missing_fdi_numbers ?? []),
    ],
    excluded_fragment_count:
      (upperDiagnostic.excluded_fragment_count ?? 0) +
      (lowerDiagnostic.excluded_fragment_count ?? 0),
  };
}

function mergeAnatomicalIntelligence(
  upper: PipelineDiagnostic["anatomical_intelligence"],
  lower: PipelineDiagnostic["anatomical_intelligence"],
): PipelineDiagnostic["anatomical_intelligence"] {
  if (!upper && !lower) return null;
  if (!upper) return lower ?? null;
  if (!lower) return upper;
  return {
    anatomy_extent: "crown_only_stl",
    landmarks_available: upper.landmarks_available || lower.landmarks_available,
    local_axes_available: upper.local_axes_available || lower.local_axes_available,
    movement_frames_available: upper.movement_frames_available || lower.movement_frames_available,
    arch_orientation_available:
      upper.arch_orientation_available || lower.arch_orientation_available,
    arch_form_available: upper.arch_form_available || lower.arch_form_available,
    midline_available: upper.midline_available || lower.midline_available,
    occlusion: upper.occlusion.availability === "unavailable" ? upper.occlusion : lower.occlusion,
    data_quality: {
      ...lower.data_quality,
      incomplete_scans: upper.data_quality.incomplete_scans || lower.data_quality.incomplete_scans,
      missing_teeth: upper.data_quality.missing_teeth || lower.data_quality.missing_teeth,
      ambiguous_identity:
        upper.data_quality.ambiguous_identity || lower.data_quality.ambiguous_identity,
      incomplete_occlusion: true,
      missing_anatomy: true,
      anatomy_extent: "crown_only_stl",
      findings: [...upper.data_quality.findings, ...lower.data_quality.findings],
      requires_review: true,
    },
  };
}
