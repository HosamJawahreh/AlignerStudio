/**
 * UX-2R — merge PRESENTATION_ONLY reconstruction meshes onto clinical review stages.
 * Never mutates TreatmentSession / clinical tooth identity fields.
 */

import type { ReviewStage, ReviewToothMesh } from "../review/types";

export type ReconstructionPhase =
  | "SEGMENTED"
  | "REBUILDING"
  | "BASE_BUILDING"
  | "REBUILT"
  | "REBUILT_WITHOUT_BASE"
  | "VERIFY"
  | "FAILED";

export interface ReconstructionPresentationTooth {
  toothRef: string;
  instanceId: number;
  arch: "upper" | "lower" | string;
  role: "tooth" | "gingiva" | "presentation_base" | string;
  vertices: [number, number, number][];
  faces: [number, number, number][];
  geometryClassification?: string;
  presentationOnly?: boolean;
}

export interface LabeledSourcePresentationArch {
  arch: "upper" | "lower";
  vertices: [number, number, number][];
  faces: [number, number, number][];
  vertexLabels: number[];
  /** Frozen per-source-face instance state: -1 observed gingiva, -2 uncertain, >=0 tooth. */
  faceLabels?: number[];
  /** Explicit identity mapping into source face order, when proven by the artifact. */
  sourceFaceIndices?: number[];
  /** S4 verified observed gingiva face IDs, exact subset of sourceFaceIndices. */
  observedGingivaFaceIndices?: number[];
  /** PRESENTATION_ONLY cervical-smoothed labels for coloring (not clinical truth). */
  presentationVertexLabels?: number[];
  /** PRESENTATION_DENTAL_MODEL positions; clinical vertices stay immutable. */
  presentationVertices?: [number, number, number][];
  boundaryField?: number[];
  /** PRESENTATION_ONLY keep-face mask; source topology unchanged. */
  visibleFaceMask?: boolean[];
  /** UX-2R v7/v8 cervical TG curves (PRESENTATION_ONLY / DERIVED). */
  cervicalBoundaryCurves?: {
    segmentationBoundaryCurveVersion?: string;
    harmonicCervicalFieldVersion?: string;
    truthState?: string;
    artifactLayer?: string;
    method?: string;
    sourceSha?: string;
    labelHash?: string;
    rendererStyle?: string;
    chains: Array<{
      instanceId: number;
      kind: string;
      closed: boolean;
      points: [number, number, number][];
    }>;
  } | null;
  presentationBoundary?: "flat" | "interpolate" | "boundary_aa" | "boundary_field";
  geometryClass?: string;
  presentationTruthState?: string;
  presentationMethod?: string;
  sourceSha?: string;
  truthState?: string;
  geometryDelta?: number;
}

export interface ReconstructionPresentationPayload {
  case_id: string;
  phase?: string;
  reconstruction_run_id?: string;
  algorithm?: string;
  algorithm_version?: string;
  artifact_sha256?: string;
  truth_state?: string;
  /** UX-2R v5: original mesh + labels — preferred over extracted teeth for SEGMENTED. */
  segmentation_surface_mode?: string;
  labeled_source?: LabeledSourcePresentationArch[];
  teeth: ReconstructionPresentationTooth[];
  gingiva: ReconstructionPresentationTooth[];
  designed_gingiva_preview?: boolean;
  patient_gingiva_status?: "review" | "failed" | string;
  patient_gingiva_note?: string;
  presentationBases?: ReconstructionPresentationTooth[];
  presentationBaseArtifacts?: Record<string, { artifact_sha256?: string; method_version?: string }>;
  runtime_ms?: number;
  cache_hit?: boolean;
}

export function mergeReconstructionIntoStage(
  stage: ReviewStage | null,
  presentation: ReconstructionPresentationPayload | null,
): ReviewStage | null {
  if (!stage) return null;
  if (!presentation?.teeth?.length) return stage;
  const byRef = new Map(presentation.teeth.map((tooth) => [tooth.toothRef, tooth]));
  const teeth: ReviewToothMesh[] = stage.teeth.map((tooth) => {
    const key = tooth.toothRef ?? `instance:${tooth.instanceId}`;
    const overlay = byRef.get(key);
    if (!overlay) return tooth;
    return {
      ...tooth,
      vertices: overlay.vertices,
      faces: overlay.faces,
    };
  });
  return { ...stage, teeth };
}

export function gingivaFromPresentation(
  presentation: ReconstructionPresentationPayload | null,
): Array<{ arch: "upper" | "lower"; vertices: [number, number, number][]; faces: [number, number, number][] }> {
  if (!presentation?.gingiva?.length) return [];
  return presentation.gingiva
    .filter((entry) => entry.arch === "upper" || entry.arch === "lower")
    .map((entry) => ({
      arch: entry.arch as "upper" | "lower",
      vertices: entry.vertices,
      faces: entry.faces,
    }));
}

export function basesFromPresentation(
  presentation: ReconstructionPresentationPayload | null,
): Array<{
  arch: "upper" | "lower";
  vertices: [number, number, number][];
  faces: [number, number, number][];
  artifactSha256?: string;
  methodVersion?: string;
}> {
  if (!presentation?.presentationBases?.length) return [];
  const artifacts = presentation.presentationBaseArtifacts ?? {};
  return presentation.presentationBases
    .filter((entry) => entry.arch === "upper" || entry.arch === "lower")
    .map((entry) => {
      const arch = entry.arch as "upper" | "lower";
      const meta = artifacts[arch] ?? {};
      return {
        arch,
        vertices: entry.vertices,
        faces: entry.faces,
        artifactSha256: meta.artifact_sha256,
        methodVersion: meta.method_version,
      };
    });
}
