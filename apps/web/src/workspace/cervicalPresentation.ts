/**
 * Verify composition B — cervical presentation teeth.
 *
 * The real segmented teeth stay the clinical geometry. When the backend has derived a
 * smooth cervical margin for a tooth (PRESENTATION_ONLY / DERIVED_GEOMETRY), Verify draws
 * that geometry instead, matched strictly by `tooth_ref`. Anything unmatched, a payload in
 * the wrong frame, or a non-presentation payload leaves the clinical tooth untouched.
 */

export type CervicalArch = "upper" | "lower";

export interface CervicalPresentationTooth {
  tooth_ref: string;
  vertices: number[][];
  faces: number[][];
}

export interface CervicalPresentationPayload {
  arch: CervicalArch;
  frame: string;
  geometry_class: string;
  presentation_only: boolean;
  clinical_geometry: boolean;
  teeth: CervicalPresentationTooth[];
}

export type CervicalPresentationByArch = Partial<Record<CervicalArch, CervicalPresentationPayload>>;

export interface CervicalPresentationApi {
  getCervicalPresentation(caseId: string, arch: CervicalArch): Promise<CervicalPresentationPayload | null>;
}

export const CERVICAL_GEOMETRY_CLASS = "PRESENTATION_ONLY_DERIVED_GEOMETRY";

/** Only an explicitly presentation-only, source-frame payload may replace tooth geometry. */
export function cervicalPayloadAccepted(payload: CervicalPresentationPayload | null | undefined): boolean {
  return Boolean(
    payload &&
      payload.frame === "SOURCE_COORDINATES" &&
      payload.geometry_class === CERVICAL_GEOMETRY_CLASS &&
      payload.presentation_only === true &&
      payload.clinical_geometry === false &&
      Array.isArray(payload.teeth),
  );
}

export async function hydrateCervicalPresentation(input: {
  api: CervicalPresentationApi;
  caseId: string;
  arches: readonly CervicalArch[];
}): Promise<CervicalPresentationByArch> {
  const loaded: CervicalPresentationByArch = {};
  await Promise.all(
    input.arches.map(async (arch) => {
      try {
        const payload = await input.api.getCervicalPresentation(input.caseId, arch);
        if (payload && cervicalPayloadAccepted(payload)) loaded[arch] = payload;
      } catch {
        // Clinical teeth remain the honest fallback.
      }
    }),
  );
  return loaded;
}

interface ToothGeometryLike {
  toothRef?: string | null;
  vertices: unknown;
  faces: unknown;
}

/**
 * Replace tooth geometry by `toothRef`. Identity, movement and every other field are kept;
 * teeth without a derived counterpart are returned by reference, unchanged.
 */
export function applyCervicalPresentation<S extends { teeth: readonly ToothGeometryLike[] }>(
  stage: S | null,
  presentation: CervicalPresentationByArch,
): S | null {
  if (!stage) return stage;
  const byRef = new Map<string, CervicalPresentationTooth>();
  for (const arch of ["upper", "lower"] as const) {
    const payload = presentation[arch];
    if (!cervicalPayloadAccepted(payload)) continue;
    for (const tooth of payload!.teeth) byRef.set(tooth.tooth_ref, tooth);
  }
  if (byRef.size === 0) return stage;
  let changed = false;
  const teeth = stage.teeth.map((tooth) => {
    const derived = tooth.toothRef ? byRef.get(tooth.toothRef) : undefined;
    if (!derived || derived.vertices.length === 0 || derived.faces.length === 0) return tooth;
    changed = true;
    return { ...tooth, vertices: derived.vertices, faces: derived.faces };
  });
  return changed ? { ...stage, teeth } : stage;
}
