import type { SceneLayerRegistry } from "@alignerstudio/types";
import type { ReviewStage } from "../review/types";
import type { RealGingivaMeshInput } from "./syntheticGingiva";

export type SceneArch = "upper" | "lower";

export interface PresentationBaseMeshInput {
  arch: SceneArch;
  vertices: readonly [number, number, number][];
  faces: readonly [number, number, number][];
  artifactSha256?: string;
  methodVersion?: string;
}

export interface DentalSceneGraph {
  originalScans: Partial<Record<SceneArch, ArrayBuffer>>;
  segmentedStage: ReviewStage;
  layers: SceneLayerRegistry;
  /**
   * Optional real gingival meshes from case/pipeline data.
   * Consumed only for viewport presentation when usable.
   */
  realGingiva?: readonly RealGingivaMeshInput[];
  /** PRESENTATION_ONLY horseshoe bases; never clinical anatomy. */
  presentationBases?: readonly PresentationBaseMeshInput[];
  showPresentationBase?: boolean;
  /** R14.3 / Extrude prepared scan STLs — presentation gingiva/base only. */
  preparedPresentationScans?: Partial<Record<SceneArch, ArrayBuffer>>;
  showPreparedPresentationBase?: boolean;
  /** Keep observed gingiva visible over an accepted prepared base (composition C). */
  preparedBaseKeepsGingiva?: boolean;
}

export function createDentalSceneGraph(
  segmentedStage: ReviewStage,
  originalScans: Partial<Record<SceneArch, ArrayBuffer>>,
  layers: SceneLayerRegistry,
  realGingiva?: readonly RealGingivaMeshInput[],
  presentationBases?: readonly PresentationBaseMeshInput[],
  showPresentationBase?: boolean,
  preparedPresentationScans?: Partial<Record<SceneArch, ArrayBuffer>>,
  showPreparedPresentationBase?: boolean,
  preparedBaseKeepsGingiva?: boolean,
): DentalSceneGraph {
  return {
    originalScans,
    segmentedStage,
    layers,
    ...(realGingiva && realGingiva.length > 0 ? { realGingiva } : {}),
    ...(presentationBases && presentationBases.length > 0 ? { presentationBases } : {}),
    ...(showPresentationBase !== undefined ? { showPresentationBase } : {}),
    ...(preparedPresentationScans &&
    (preparedPresentationScans.upper || preparedPresentationScans.lower)
      ? { preparedPresentationScans }
      : {}),
    ...(showPreparedPresentationBase ? { showPreparedPresentationBase: true } : {}),
    ...(showPreparedPresentationBase && preparedBaseKeepsGingiva ? { preparedBaseKeepsGingiva: true } : {}),
  };
}
