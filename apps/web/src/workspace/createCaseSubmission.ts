/**
 * Screen 1 — Create Case submission helpers.
 * Pure validation + orchestration contract. No CAD / Edit Scans logic.
 */

export type CreateCaseArch = "upper" | "lower";

export interface CreateCaseFormInput {
  patientReference: string;
  upperFile: File | null;
  lowerFile: File | null;
}

export interface CreateCaseValidationResult {
  ok: boolean;
  errors: {
    patientReference?: string;
    upperFile?: string;
    lowerFile?: string;
  };
}

export interface CreateCaseUploadResult {
  caseId: string;
  patientReference: string;
  upperFilename: string;
  lowerFilename: string;
  upperSha256?: string | null;
  lowerSha256?: string | null;
  fixtureUsed: false;
  /** Final case payload after both uploads (source-bound; never a demo fixture). */
  caseBody: {
    id: string;
    patient_reference?: string | null;
    status?: string;
    meshes?: Array<{ arch: string; original_filename?: string | null }>;
    intake_artifacts?: Array<{
      arch?: { arch?: string } | null;
      sha256?: string | null;
    }> | null;
  };
  upperValidation: { is_valid: boolean; errors: string[]; triangle_count: number; is_watertight: boolean };
  lowerValidation: { is_valid: boolean; errors: string[]; triangle_count: number; is_watertight: boolean };
}

export interface CreateCaseApi {
  createCase(patientReference: string): Promise<{ id: string; patient_reference?: string | null }>;
  uploadMesh(
    caseId: string,
    arch: CreateCaseArch,
    file: File,
  ): Promise<{
    id: string;
    meshes?: Array<{ arch: string; original_filename?: string | null }>;
    intake_artifacts?: Array<{
      arch?: { arch?: string } | null;
      sha256?: string | null;
    }> | null;
  }>;
  validateMesh(
    caseId: string,
    arch: CreateCaseArch,
  ): Promise<{ is_valid: boolean; errors: string[]; triangle_count: number; is_watertight: boolean }>;
}

const ACCEPTED_EXTENSIONS = [".stl", ".ply", ".obj"] as const;

export function validateCreateCaseForm(input: CreateCaseFormInput): CreateCaseValidationResult {
  const errors: CreateCaseValidationResult["errors"] = {};
  const name = input.patientReference.trim();
  if (!name) {
    errors.patientReference = "Enter patient or case information.";
  }
  if (!input.upperFile) {
    errors.upperFile = "Upload the Upper scan.";
  } else if (!hasAcceptedExtension(input.upperFile.name)) {
    errors.upperFile = "Upper scan must be an STL, PLY, or OBJ file.";
  }
  if (!input.lowerFile) {
    errors.lowerFile = "Upload the Lower scan.";
  } else if (!hasAcceptedExtension(input.lowerFile.name)) {
    errors.lowerFile = "Lower scan must be an STL, PLY, or OBJ file.";
  }
  return { ok: Object.keys(errors).length === 0, errors };
}

export function hasAcceptedExtension(filename: string): boolean {
  const lower = filename.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function intakeSha(
  caseBody: Awaited<ReturnType<CreateCaseApi["uploadMesh"]>>,
  arch: CreateCaseArch,
): string | null {
  const hit = caseBody.intake_artifacts?.find((item) => item.arch?.arch === arch);
  return hit?.sha256 ?? null;
}

/**
 * Create a real case, upload the selected Upper and Lower files, validate both.
 * Never opens demo/fixture paths. Never substitutes another case's anatomy.
 */
export async function submitCreateCase(
  api: CreateCaseApi,
  input: CreateCaseFormInput,
): Promise<CreateCaseUploadResult> {
  const validation = validateCreateCaseForm(input);
  if (!validation.ok || !input.upperFile || !input.lowerFile) {
    const message =
      validation.errors.patientReference ||
      validation.errors.upperFile ||
      validation.errors.lowerFile ||
      "Complete the Create Case form.";
    throw new Error(message);
  }

  const patientReference = input.patientReference.trim();
  const created = await api.createCase(patientReference);
  if (!created?.id) {
    throw new Error("Case could not be created.");
  }

  const upperCase = await api.uploadMesh(created.id, "upper", input.upperFile);
  if (upperCase.id !== created.id) {
    throw new Error("Upper upload did not bind to the created case.");
  }
  const upperValidation = await api.validateMesh(created.id, "upper");
  if (!upperValidation.is_valid) {
    throw new Error(
      upperValidation.errors[0] || "Upper scan could not be validated. Re-select the file.",
    );
  }

  const lowerCase = await api.uploadMesh(created.id, "lower", input.lowerFile);
  if (lowerCase.id !== created.id) {
    throw new Error("Lower upload did not bind to the created case.");
  }
  const lowerValidation = await api.validateMesh(created.id, "lower");
  if (!lowerValidation.is_valid) {
    throw new Error(
      lowerValidation.errors[0] || "Lower scan could not be validated. Re-select the file.",
    );
  }

  const upperMesh = lowerCase.meshes?.find((mesh) => mesh.arch === "upper");
  const lowerMesh = lowerCase.meshes?.find((mesh) => mesh.arch === "lower");
  if (!upperMesh || !lowerMesh) {
    throw new Error("Both Upper and Lower scans must be stored on the case.");
  }

  return {
    caseId: created.id,
    patientReference,
    upperFilename: input.upperFile.name,
    lowerFilename: input.lowerFile.name,
    upperSha256: intakeSha(upperCase, "upper") ?? intakeSha(lowerCase, "upper"),
    lowerSha256: intakeSha(lowerCase, "lower"),
    fixtureUsed: false,
    caseBody: lowerCase,
    upperValidation,
    lowerValidation,
  };
}
