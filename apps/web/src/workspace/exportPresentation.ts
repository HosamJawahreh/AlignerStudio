/**
 * UX-9 — Export + reopen + reverify presentation.
 * Reuses existing ZIP export / audit_verify and manufacturing verification records.
 * Never claims printable / clinically approved / manufacturing certified without evidence.
 */

import type {
  FinalReviewDocument,
  ManufacturingDocument,
  ValidationDocument,
} from "@alignerstudio/contracts";
import { doctorizeLabel } from "./validationPresentation";

export type ExportDeskStatus =
  | "PREPARING"
  | "READY"
  | "EXPORTED"
  | "VERIFICATION_REQUIRED"
  | "VERIFICATION_PASSED"
  | "VERIFICATION_FAILED";

export interface ExportAuditSnapshot {
  verified?: boolean;
  manifest_hash_matches?: boolean;
  missing_files?: string[];
  hash_mismatches?: string[];
  clinical_approval?: boolean;
  package_kind?: string | null;
  plan_version?: string | number | null;
  treatment_plan_id?: string | null;
  reopen_mode?: string | null;
  verified_files?: Array<{ path?: string; sha256?: string }>;
  provenance?: unknown;
  session_reimport_available?: boolean;
  archive_entries?: string[];
}

export interface ExportManifestSnapshot {
  manifest_hash?: string | null;
  plan_version?: string | number | null;
  treatment_plan_id?: string | null;
  staging_hash?: string | null;
  validation_hash?: string | null;
  files?: Array<{ path?: string; sha256?: string }>;
  provenance?: unknown;
  clinical_approval?: boolean;
  source_setup_staging_validation_hashes?: {
    plan_id?: string;
    plan_version_id?: string;
    staging_id?: string;
    validation_report_id?: string;
    source?: Record<string, unknown>;
  };
}

export interface ExportPreflight {
  caseLabel: string;
  approvedVersionLabel: string;
  archLabel: string;
  stagesLabel: string;
  outputLabel: string;
  validationLabel: string;
}

export interface ExportPackageSummary {
  fileCount: number;
  filePaths: string[];
  versions: {
    plan: string | null;
    staging: string | null;
    validation: string | null;
    reviewed: string | null;
    manufacturingPrep: string | null;
  };
  sourceIdentity: string;
  validationSnapshot: string;
  provenanceLabel: string;
  technicalHashes: Array<{ label: string; value: string }>;
  clinicalApprovalClaimed: boolean;
}

export interface ExportReverifyView {
  originalExport: string;
  reopenedData: string;
  checks: Array<{ id: string; label: string; status: "Ready" | "Checked" | "Missing" | "Mismatch" }>;
  result: "MATCH" | "MISMATCH" | "NOT_AVAILABLE";
  resultLabel: string;
  blocked: boolean;
  gateQuestion: string;
  gateAnswer: string;
}

export interface ExportDeskSummary {
  status: ExportDeskStatus;
  statusLabel: string;
  headline: string;
  preflight: ExportPreflight;
  packageSummary: ExportPackageSummary;
  reverify: ExportReverifyView;
  canExport: boolean;
  canReopen: boolean;
  canReverify: boolean;
  honestyNote: string;
  hasPackage: boolean;
}

const STATUS_LABEL: Record<ExportDeskStatus, string> = {
  PREPARING: "Preparing",
  READY: "Ready",
  EXPORTED: "Exported",
  VERIFICATION_REQUIRED: "Verification required",
  VERIFICATION_PASSED: "Verification passed",
  VERIFICATION_FAILED: "Verification failed",
};

function activeMfgRow<T extends object>(
  rows: readonly T[] | undefined,
  activeId: string | null | undefined,
  idKey: keyof T,
): T | null {
  const list = rows ?? [];
  return list.find((item) => item[idKey] === activeId) ?? list.at(-1) ?? null;
}

function activeReview(document: FinalReviewDocument | null | undefined) {
  const rows = document?.reviews ?? [];
  return rows.find((item) => item.review_id === document?.active_review_id) ?? rows.at(-1) ?? null;
}

function shortId(value: unknown): string | null {
  if (value == null || value === "") return null;
  const text = String(value);
  return text.length > 16 ? `${text.slice(0, 12)}…` : text;
}

function provenanceLabel(value: unknown): string {
  if (!value) return "Not recorded";
  if (typeof value === "string") return doctorizeLabel(value);
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    const parts = ["plan", "staging", "validation", "author_role", "method"]
      .map((key) => record[key])
      .filter((item) => typeof item === "string") as string[];
    if (parts.length) return parts.map((item) => doctorizeLabel(item)).join(" · ");
  }
  return "Recorded";
}

function validationLabel(validation: ValidationDocument | null | undefined): string {
  if (!validation) return "Not available";
  if (validation.freshness === "stale") return "Stale";
  const report =
    validation.reports?.find((item) => item.validation_id === validation.active_report_id) ??
    validation.reports?.at(-1);
  if (!report) return "Not available";
  const findings = report.findings ?? [];
  if (findings.some((item) => item.state === "invalid" || item.blocking)) return "Needs review";
  return "Ready";
}

function manufacturingVerification(document: ManufacturingDocument | null | undefined) {
  return activeMfgRow(
    document?.verifications,
    document?.active_verification_id,
    "verification_id",
  );
}

function manufacturingExport(document: ManufacturingDocument | null | undefined) {
  return activeMfgRow(document?.exports, document?.active_export_id, "export_id");
}

function manufacturingPackage(document: ManufacturingDocument | null | undefined) {
  return activeMfgRow(document?.packages, document?.active_package_id, "package_id");
}

function manufacturingPrep(document: ManufacturingDocument | null | undefined) {
  return activeMfgRow(document?.preparations, document?.active_preparation_id, "preparation_id");
}

function manufacturingArtifact(document: ManufacturingDocument | null | undefined) {
  return activeMfgRow(document?.artifacts, document?.active_artifact_id, "artifact_id");
}

export function buildExportDeskSummary(input: {
  caseId?: string | null;
  arch?: string | null;
  stageIndex?: number | null;
  manufacturing?: ManufacturingDocument | null;
  validation?: ValidationDocument | null;
  finalReview?: FinalReviewDocument | null;
  lastManifest?: ExportManifestSnapshot | null;
  lastAudit?: ExportAuditSnapshot | null;
  preparing?: boolean;
  exportAvailable?: boolean;
}): ExportDeskSummary {
  const manufacturing = input.manufacturing ?? null;
  const validation = input.validation ?? null;
  const review = activeReview(input.finalReview);
  const binding = review?.version_binding;
  const mfgExport = manufacturingExport(manufacturing);
  const mfgVerify = manufacturingVerification(manufacturing);
  const mfgPackage = manufacturingPackage(manufacturing);
  const prep = manufacturingPrep(manufacturing);
  const artifact = manufacturingArtifact(manufacturing);
  const manifest = input.lastManifest ?? null;
  const audit = input.lastAudit ?? null;

  const hasZipExport = Boolean(manifest?.manifest_hash || manifest?.files?.length);
  const hasMfgExport = Boolean(mfgExport?.exported_sha256 || mfgExport?.export_id);
  const hasPackage = hasZipExport || hasMfgExport || Boolean(mfgPackage?.package_id);

  const auditFailed =
    audit != null &&
    (audit.verified === false ||
      (audit.hash_mismatches?.length ?? 0) > 0 ||
      (audit.missing_files?.length ?? 0) > 0 ||
      audit.manifest_hash_matches === false);
  const auditPassed = audit != null && audit.verified === true && !auditFailed;

  const mfgState = String(mfgVerify?.verification_state ?? "").toUpperCase();
  const mfgMismatch =
    mfgState === "MISMATCH" ||
    Boolean(
      mfgVerify?.export_hash &&
        mfgVerify.reopened_hash &&
        mfgVerify.export_hash !== mfgVerify.reopened_hash,
    );
  const mfgMatch = mfgState === "MATCH";

  let status: ExportDeskStatus;
  if (input.preparing) {
    status = "PREPARING";
  } else if (auditFailed || mfgMismatch) {
    status = "VERIFICATION_FAILED";
  } else if (auditPassed || mfgMatch) {
    status = "VERIFICATION_PASSED";
  } else if (hasPackage && audit == null && !mfgVerify) {
    status = "VERIFICATION_REQUIRED";
  } else if (hasPackage) {
    status = "EXPORTED";
  } else {
    status = "READY";
  }

  const clinicalClaimed = Boolean(
    audit?.clinical_approval === true ||
      manifest?.clinical_approval === true ||
      manufacturing?.clinically_approved === true ||
      input.finalReview?.clinical_approval === true,
  );

  const filePaths =
    (manifest?.files?.map((item) => item.path).filter(Boolean) as string[] | undefined) ??
    (audit?.verified_files?.map((item) => item.path).filter(Boolean) as string[] | undefined) ??
    (audit?.archive_entries ?? []);

  const sourceHashes = manifest?.source_setup_staging_validation_hashes?.source;
  const sourceIdentity = sourceHashes
    ? Object.keys(sourceHashes).length
      ? Object.entries(sourceHashes)
          .map(([arch, value]) => {
            const hash =
              value && typeof value === "object" && "sha256" in value
                ? shortId((value as { sha256?: string }).sha256)
                : shortId(value);
            return `${arch}: ${hash ?? "recorded"}`;
          })
          .join(" · ")
      : "Source identity recorded"
    : artifact?.geometry_hash
      ? `Geometry ${shortId(artifact.geometry_hash)}`
      : "Source identity not in package yet";

  const technicalHashes: Array<{ label: string; value: string }> = [];
  if (manifest?.manifest_hash) {
    technicalHashes.push({ label: "Manifest", value: String(manifest.manifest_hash) });
  }
  if (mfgExport?.exported_sha256) {
    technicalHashes.push({ label: "Export", value: String(mfgExport.exported_sha256) });
  }
  if (mfgVerify?.export_hash) {
    technicalHashes.push({ label: "Original export", value: String(mfgVerify.export_hash) });
  }
  if (mfgVerify?.reopened_hash) {
    technicalHashes.push({ label: "Re-opened", value: String(mfgVerify.reopened_hash) });
  }
  if (mfgPackage?.manifest_hash) {
    technicalHashes.push({ label: "Package manifest", value: String(mfgPackage.manifest_hash) });
  }
  for (const file of (manifest?.files ?? []).slice(0, 12)) {
    if (file.path && file.sha256) {
      technicalHashes.push({ label: file.path, value: String(file.sha256) });
    }
  }

  const blocked = status === "VERIFICATION_FAILED";
  const reverifyResult: ExportReverifyView["result"] = blocked
    ? "MISMATCH"
    : status === "VERIFICATION_PASSED"
      ? "MATCH"
      : "NOT_AVAILABLE";

  const checks: ExportReverifyView["checks"] = [
    {
      id: "source",
      label: "Source",
      status: sourceHashes || artifact?.geometry_hash ? "Checked" : hasPackage ? "Missing" : "Ready",
    },
    {
      id: "setup",
      label: "Setup",
      status: binding?.setup_version != null || manifest?.plan_version != null ? "Checked" : "Ready",
    },
    {
      id: "staging",
      label: "Staging",
      status:
        binding?.staging_version != null || manifest?.staging_hash != null ? "Checked" : "Ready",
    },
    {
      id: "validation",
      label: "Validation",
      status:
        binding?.validation_version != null || manifest?.validation_hash != null
          ? "Checked"
          : "Ready",
    },
    {
      id: "artifacts",
      label: "Artifacts",
      status: filePaths.length || artifact ? "Checked" : "Ready",
    },
    {
      id: "manifest",
      label: "Manifest",
      status: blocked
        ? "Mismatch"
        : audit?.manifest_hash_matches === true || manifest?.manifest_hash
          ? "Checked"
          : "Ready",
    },
  ];
  if (blocked) {
    for (const check of checks) {
      if (
        (audit?.hash_mismatches ?? []).some((path) =>
          path.toLowerCase().includes(check.id === "artifacts" ? "stage" : check.id),
        )
      ) {
        check.status = "Mismatch";
      }
    }
    if (audit?.manifest_hash_matches === false) {
      const manifestCheck = checks.find((item) => item.id === "manifest");
      if (manifestCheck) manifestCheck.status = "Mismatch";
    }
  }

  const approvedVersion =
    review?.doctor_decision === "APPROVED_FOR_PRODUCTION_REVIEW" ||
    input.finalReview?.clinical_approval
      ? `Review v${review?.version ?? "—"}`
      : review
        ? `Reviewed v${review.version ?? "—"}`
        : "Not reviewed";

  let headline: string;
  switch (status) {
    case "PREPARING":
      headline = "Preparing the export package.";
      break;
    case "VERIFICATION_PASSED":
      headline = "Exported case survived the round trip.";
      break;
    case "VERIFICATION_FAILED":
      headline = "Round-trip check failed. Exported artifacts were not repaired.";
      break;
    case "VERIFICATION_REQUIRED":
      headline = "Package is ready. Re-open and verify before relying on this export.";
      break;
    case "EXPORTED":
      headline = "Package exported. Verification is still required.";
      break;
    default:
      headline = "Review the package summary, then export the case.";
  }

  return {
    status,
    statusLabel: STATUS_LABEL[status],
    headline,
    preflight: {
      caseLabel: input.caseId ? String(input.caseId).slice(0, 12) : "—",
      approvedVersionLabel: approvedVersion,
      archLabel: input.arch
        ? input.arch[0]!.toUpperCase() + input.arch.slice(1)
        : "—",
      stagesLabel:
        input.stageIndex != null
          ? `Stage ${input.stageIndex}`
          : prep?.selected_stage != null
            ? `Stage ${prep.selected_stage}`
            : (mfgPackage?.manifest?.stages?.length ?? 0) > 0
              ? `Stages ${(mfgPackage?.manifest?.stages ?? []).join(", ")}`
              : "Not selected",
      outputLabel: "ZIP package",
      validationLabel: validationLabel(validation),
    },
    packageSummary: {
      fileCount: filePaths.length,
      filePaths,
      versions: {
        plan: shortId(manifest?.plan_version ?? binding?.setup_version ?? null),
        staging: shortId(manifest?.staging_hash ?? binding?.staging_version ?? null),
        validation: shortId(manifest?.validation_hash ?? binding?.validation_version ?? null),
        reviewed: review?.version != null ? String(review.version) : null,
        manufacturingPrep:
          binding?.manufacturing_prep_version != null
            ? String(binding.manufacturing_prep_version)
            : prep?.version != null
              ? String(prep.version)
              : null,
      },
      sourceIdentity,
      validationSnapshot: validationLabel(validation),
      provenanceLabel: provenanceLabel(
        audit?.provenance ?? manifest?.provenance ?? review?.provenance ?? prep?.provenance,
      ),
      technicalHashes,
      clinicalApprovalClaimed: clinicalClaimed,
    },
    reverify: {
      originalExport: shortId(mfgVerify?.export_hash ?? manifest?.manifest_hash) ?? "Not exported yet",
      reopenedData:
        shortId(mfgVerify?.reopened_hash) ??
        (audit ? (auditPassed ? "Matches original" : "Does not match") : "Not re-opened yet"),
      checks,
      result: reverifyResult,
      resultLabel:
        reverifyResult === "MATCH"
          ? "Match"
          : reverifyResult === "MISMATCH"
            ? "Blocked"
            : "Not verified yet",
      blocked,
      gateQuestion: "Did my exported case survive the round trip?",
      gateAnswer:
        reverifyResult === "MATCH"
          ? "Yes"
          : reverifyResult === "MISMATCH"
            ? "No — blocked"
            : "Not checked yet",
    },
    canExport: Boolean(input.exportAvailable !== false) && !input.preparing,
    canReopen: hasPackage && !input.preparing,
    canReverify: hasPackage && !input.preparing,
    honestyNote: clinicalClaimed
      ? "Clinical approval is recorded separately. Export success is not printable certification."
      : "This export is not printable, clinically approved, or manufacturing certified.",
    hasPackage,
  };
}
