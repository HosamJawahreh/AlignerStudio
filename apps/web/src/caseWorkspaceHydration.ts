import type { Case, IntakeArtifact } from "@alignerstudio/contracts";

export type Arch = "upper" | "lower";

export interface ArchUpload {
  filename: string;
  size: number;
  state: "empty" | "uploading" | "valid" | "invalid" | "error";
  validation: unknown;
  intake?: IntakeArtifact | null;
  message?: string;
}

const EMPTY_UPLOAD: ArchUpload = {
  filename: "",
  size: 0,
  state: "empty",
  validation: null,
  intake: null,
};

/** Doctor-facing active-case label — never "No case loaded" when a case exists. */
export function caseDisplayName(caseRecord: Case | null | undefined, fallback = ""): string {
  if (!caseRecord?.id) return fallback || "No case loaded";
  const reference = (caseRecord.patient_reference ?? "").trim();
  if (reference) return reference;
  return `Case ${caseRecord.id.slice(0, 8)}`;
}

function archFromIntake(item: IntakeArtifact): Arch | null {
  const raw = item.arch;
  const value = typeof raw === "string" ? raw : raw?.arch;
  if (value === "upper" || value === "lower") return value;
  return null;
}

/** Hydrate intake readiness from meshes and/or intake_artifacts (V1-X demo has artifacts, empty meshes). */
export function archUploadsFromCase(caseRecord: Case): Record<Arch, ArchUpload> {
  const uploads: Record<Arch, ArchUpload> = {
    upper: { ...EMPTY_UPLOAD },
    lower: { ...EMPTY_UPLOAD },
  };

  for (const mesh of caseRecord.meshes ?? []) {
    const arch = mesh.arch as Arch;
    if (arch !== "upper" && arch !== "lower") continue;
    const intake =
      caseRecord.intake_artifacts?.find((item) => archFromIntake(item) === arch) ?? null;
    uploads[arch] = {
      filename: mesh.original_filename || `${arch}.stl`,
      size: 0,
      state: "valid",
      validation: null,
      intake,
    };
  }

  for (const intake of caseRecord.intake_artifacts ?? []) {
    const arch = archFromIntake(intake);
    if (!arch) continue;
    if (uploads[arch].state === "valid" && uploads[arch].intake) {
      uploads[arch] = { ...uploads[arch], intake };
      continue;
    }
    const sha = intake.sha256 ? `${intake.sha256.slice(0, 8)}.stl` : `${arch}.stl`;
    uploads[arch] = {
      filename: uploads[arch].filename || sha,
      size: uploads[arch].size,
      state: "valid",
      validation: null,
      intake,
    };
  }

  return uploads;
}

export function segmentationSourceSha(intake?: IntakeArtifact | null): string | null {
  const segmentation = intake?.segmentation as
    | {
        source_sha256?: string | null;
        active_run?: { source_sha256?: string | null };
      }
    | null
    | undefined;
  return (
    segmentation?.active_run?.source_sha256 ??
    segmentation?.source_sha256 ??
    intake?.sha256 ??
    null
  );
}

export function segmentationPreparedSha(intake?: IntakeArtifact | null): string | null {
  const segmentation = intake?.segmentation as
    | {
        prepared_sha256?: string | null;
        active_run?: { prepared_sha256?: string | null };
      }
    | null
    | undefined;
  return segmentation?.active_run?.prepared_sha256 ?? segmentation?.prepared_sha256 ?? null;
}
