import type { AutoScanPreparationStatus } from "../workspace/autoScanPreparation";
import type { ReconServerStatus } from "../workspace/autoReconstruction";
import type { CervicalPresentationPayload } from "../workspace/cervicalPresentation";
import type { GingivaPresentationPayload } from "../workspace/gingivaPresentation";
import type { ArchIdentityPayload } from "../workspace/toothIdentity";
import type {
  AutomaticReviewDraft,
  VerifyAcceptedState,
  VerifyDecisionAction,
  VerifyReview,
} from "../workspace/verifyReview";
import type {
  AnatomicalIntelligencePayload,
  ArchMeasurementsPayload,
  Case,
  CaseDentalIntelligencePayload,
  DoctorPrescription,
  GingivaSegmentationResult,
  MeshValidationResult,
  PreparationJob,
  SegmentationJob,
  ToothCoordinateSystemPayload,
  ToothLandmarksPayload,
  TreatmentPlan,
} from "@alignerstudio/contracts";
import type { RemainingTimePayload } from "../performance/remainingTime";
import type { MovementSummary, ReviewBundle, TreatmentSetupComparison, TreatmentSetupVersionMeta } from "../review/types";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  `${window.location.protocol}//${window.location.hostname}:8000`;

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = 180000,
): Promise<T> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, { ...init, signal: controller.signal });
    if (!response.ok) {
      const body = await response.text();
      throw new Error(`Request to ${path} failed (${response.status}): ${body}`);
    }
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error(`The case analysis is still running. Request timed out while waiting for ${path}.`);
    }
    if (error instanceof TypeError && error.message === "Failed to fetch") {
      throw new Error(`The API connection was interrupted while requesting ${path}. Check that the local API is running.`);
    }
    throw error;
  } finally {
    window.clearTimeout(timeout);
  }
}

/** A rejected Verify review request; `code` is the server's reason (e.g. `duplicate_fdi`). */
export class VerifyReviewRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string | null,
  ) {
    super(message);
  }
}

async function verifyReviewRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    cache: "no-store",
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!response.ok) {
    let code: string | null = null;
    let message = `Request failed (${response.status})`;
    try {
      const detail = (await response.json())?.detail;
      if (detail && typeof detail === "object") {
        code = typeof detail.code === "string" ? detail.code : null;
        message = typeof detail.message === "string" ? detail.message : message;
      }
    } catch {
      // Non-JSON error body: keep the status message.
    }
    throw new VerifyReviewRequestError(message, response.status, code);
  }
  return (await response.json()) as T;
}

export interface DemoTreatmentResponse {
  case: Case;
  review_bundle: ReviewBundle;
  demo_case_id?: string;
  source?: string;
}

export interface ExportDownload {
  blob: Blob;
  manifest: Record<string, unknown> | null;
  filename: string;
}

export interface ProcessingStatus {
  job_id: string;
  case_id: string;
  /** Hash of case mesh inputs for this job identity. */
  input_hash?: string | null;
  overall_progress: number;
  current_stage: string;
  stage_status: "PROCESSING" | "COMPLETED" | "FAILED" | "CANCELLED" | "STALE" | "INTERRUPTED";
  stage_progress: number | null;
  completed_stages: string[];
  pending_stages: string[];
  error_state: boolean;
  error_code: string | null;
  user_message: string;
  technical_diagnostic?: string | null;
  created_at?: string;
  started_at: string;
  updated_at: string;
  heartbeat_at?: string;
  completed_at: string | null;
  elapsed_seconds?: number;
  /** Present when the API computed an evidence-based estimate. Absence means no estimate. */
  remaining_time?: RemainingTimePayload | null;
  upper_status?: string;
  lower_status?: string;
  planning_status?: string;
  result?: string | null;
}

export interface PipelineDiagnostic {
  state:
    | "model_unavailable"
    | "blocked_by_environment"
    | "segmentation_failed"
    | "identification_incomplete"
    | "planning_unavailable"
    | "planning_ready";
  source_kind: "uploaded_real_case" | "validated_real_case";
  segmentation_runtime_ms: number | null;
  total_runtime_ms: number;
  tooth_instance_count: number;
  identification_confidence: number | null;
  identified_teeth: number;
  uncertain_teeth: number;
  unidentified_teeth: number;
  validation_findings: string[];
  failures: string[];
  arch_analysis_available: boolean;
  notes: string[];
  model_name?: string | null;
  model_version?: string | null;
  runtime?: Record<string, unknown> | null;
  timings_ms?: Record<string, number> | null;
  segmentation_summary?: {
    arch: "upper" | "lower";
    model_name: string;
    model_source_revision: string;
    checkpoint_bundle_sha256: string;
    source_mesh_sha256: string;
    source_face_count: number;
    mapped_face_count: number;
    face_mapping_status: "verified" | "failed";
    face_mapping: string;
    tooth_face_count: number;
    gingiva_face_count: number;
    uncertain_face_count: number;
    unassigned_face_count: number;
    semantic_uncertain_face_count: number;
    tooth_instance_count: number;
    runtime_seconds: number;
    peak_rss_bytes: number;
    semantic_labels_are_fdi: false;
    corner_confidence_available: false;
    prediction_is_machine_output_requires_review: true;
  } | null;
  segmentation_by_arch?: Partial<
    Record<"upper" | "lower", PipelineDiagnostic["segmentation_summary"]>
  >;
  gingiva_segmentation?: GingivaSegmentationResult | null;
  gingiva_segmentation_by_arch?: Partial<
    Record<"upper" | "lower", GingivaSegmentationResult | null>
  >;
  segmentation_artifact?: {
    path: string;
    sha256: string;
    format: string;
    schema: string;
    source_mesh_sha256: string;
    checkpoint_bundle_sha256: string;
    run_id: string;
    inference_log: string;
  } | null;
  provenance?: "real" | "generated" | "experimental" | "fixture" | "clinically_reviewed";
  fixture?: boolean;
  experimental?: boolean;
  fdi_assignments?: [number, number | null][];
  duplicate_fdi_numbers?: number[];
  missing_fdi_numbers?: number[];
  excluded_fragment_count?: number;
  tooth_instances?: PipelineToothInstance[];
  arch_measurements?: ArchMeasurementsPayload | null;
  anatomical_intelligence?: AnatomicalIntelligencePayload | null;
  dental_intelligence?: CaseDentalIntelligencePayload | null;
  arch?: "upper" | "lower" | null;
  backend?: string | null;
  segmentation_truth_state?:
    | "verified"
    | "computed"
    | "requires_review"
    | "not_available"
    | "failed"
    | "blocked_by_environment"
    | null;
  runtime_blocker?: string | null;
  recoverable?: boolean | null;
  /** Clinical status. Engineering text stays in failures and server logs. */
  doctor_status?: "completed" | "requires_review" | "failed" | "unavailable" | null;
  doctor_message?: string | null;
  /** False when repeating the request cannot segment this arch. */
  retry_available?: boolean | null;
  /** Closed runtime code. Doctor copy is doctor_message; this code is for status, not display. */
  runtime_reason?:
    | "model_missing"
    | "checkpoint_incompatible"
    | "pytorch_missing"
    | "cuda_unavailable"
    | "nvidia_driver_failure"
    | "custom_operator_unavailable"
    | "insufficient_memory"
    | "unsupported_scan"
    | "inference_failure"
    | "label_reconstruction_failure"
    | null;
  preprocessing?: {
    arch?: string;
    source_mesh_sha256?: string;
    source_bytes_modified?: boolean;
    vertex_count?: number | null;
    face_count?: number | null;
    units?: string;
    coordinate_system?: string;
  } | null;
  /** Segmentation never needs doctor markers (Screen 2 has no marker step). */
  markers_required?: false;
  /** Segmentation never consumes doctor markers; optional legacy annotations stay unused. */
  markers_consumed_by_segmentation?: false;
}

/** Persisted segmentation run for the current upload (workflow state, not clinical truth). */
export interface PersistedSegmentationRun {
  arch: "upper" | "lower";
  state: "none" | "stale" | "ready" | "failed";
  markers_required: false;
  markers_consumed_by_segmentation: false;
  source_mesh_sha256?: string | null;
  completed_at?: string | null;
  result: PipelineDiagnostic | null;
}

export interface Phase3IdentityPreviewResult {
  state: "available" | "running" | "ready" | "failed";
  preview_id?: string;
  model: { name: string; version: string; checkpoint_sha256: Record<string, string> };
  requires_review: true;
  instances?: Array<{
    instance_id: number;
    official_fdi: number | null;
    proposed_fdi: number | null;
    flags: string[];
    source_face_count: number;
  }>;
  face_count?: number;
  changed_face_count?: number;
  decision?: { action: "retain_official" | "reject_experiment"; recorded_at: string } | null;
  error?: string;
}

export type BoundaryReviewStatus =
  | "COMPUTED"
  | "VALID"
  | "INVALID"
  | "NEEDS_REVIEW"
  | "DOCTOR_ACCEPTED"
  | "DOCTOR_EDITED"
  | "STALE";

export interface BoundaryReviewTooth {
  key: string;
  arch: "upper" | "lower";
  tooth_instance_id: number;
  label: string;
  status: BoundaryReviewStatus;
  fingerprint: string | null;
  issues: string[];
  messages: string[];
  metrics: Record<string, number | null>;
  accepted: { accepted_at: string; via: string; edited: boolean } | null;
  edited: boolean;
  point_count: number;
}

export interface BoundaryArchReview {
  arch: "upper" | "lower";
  computed: boolean;
  teeth: BoundaryReviewTooth[];
  counts: Record<string, number>;
  source_scan_sha256: string;
  variant: string | null;
  label_source?: string | null;
}

export interface BoundaryGate {
  ready: boolean;
  not_computed_arches: string[];
  blocking: { key: string; label: string; status: BoundaryReviewStatus; messages: string[] }[];
  counts: Record<string, number>;
}

export interface BoundaryReview {
  case_id: string;
  version: string;
  truth_class: "PRESENTATION_ONLY";
  arches: BoundaryArchReview[];
  gate: BoundaryGate;
}

export interface BoundaryAcceptResult extends BoundaryReview {
  accepted: { key: string; label: string }[];
  refused: { key: string; label?: string; reason: string; message: string; issues?: string[] }[];
}

export interface BoundaryEditResult {
  case_id: string;
  arch: "upper" | "lower";
  artifact: { boundary_vertices: [number, number, number][]; tooth_instance_id: number };
  /** False when the brush did not reach the polyline; nothing was persisted. */
  changed: boolean;
  tooth: BoundaryReviewTooth | null;
  review: BoundaryReview;
}

export interface BoundaryJobArch {
  state: "queued" | "processing" | "completed" | "failed";
  reused: boolean;
  started_at: string | null;
  ended_at: string | null;
  runtime_ms: number | null;
  error: { code: string; message: string } | null;
}

export interface BoundaryJob {
  job_id: string;
  case_id: string;
  kind: "boundary_compute";
  state: "processing" | "completed" | "failed";
  phase: string;
  progress: number;
  message: string;
  error: { code: string; message: string } | null;
  arches: Partial<Record<"upper" | "lower", BoundaryJobArch>>;
}

export interface PipelineToothInstance {
  instance_id: number;
  /** Per-arch segmentation label. Upper and Lower reuse the same values. */
  arch_instance_id?: number;
  fdi_number: number | null;
  tooth_ref?: string | null;
  semantic_label?: number | null;
  planning_mode?: "clinical_fdi" | "semantic_only_experimental";
  arch: "upper" | "lower";
  vertices: [number, number, number][];
  faces: [number, number, number][];
  centroid: [number, number, number];
  confidence: number | null;
  identification_status?: string;
  identification_reasons?: string[];
  landmarks?: ToothLandmarksPayload | null;
  coordinate_system?: ToothCoordinateSystemPayload | null;
  movement_reference_frame?: ToothCoordinateSystemPayload | null;
  anatomy_extent?: "crown_only_stl" | "root_bone_cbct";
  provenance: "real" | "generated" | "experimental" | "fixture" | "clinically_reviewed";
  fixture: boolean;
  experimental: boolean;
  /** Triangle indices in the original uploaded mesh, parallel to `faces`. */
  source_face_indices?: number[];
  confidence_available?: boolean;
}

function constraintBody(
  constraint?: {
    maxAbsTranslation: number | null;
    maxAbsRotationDegrees: number | null;
    override: boolean;
  } | null,
): Record<string, number | boolean | null> {
  if (
    !constraint ||
    (constraint.maxAbsTranslation == null && constraint.maxAbsRotationDegrees == null)
  ) {
    return {};
  }
  return {
    max_abs_translation: constraint.maxAbsTranslation,
    max_abs_rotation_degrees: constraint.maxAbsRotationDegrees,
    constraint_override: constraint.override,
  };
}

export const api = {
  updateDoctorPrescription(caseId: string, prescription: DoctorPrescription): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/foundation/prescription`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...prescription, actor_role: "doctor" }),
    });
  },

  transitionDoctorLifecycle(caseId: string, to: string): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/foundation/lifecycle`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ to, actor_role: "doctor" }),
    });
  },

  recordDoctorReview(
    caseId: string,
    body: { action: string; comment?: string; target?: string },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/foundation/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, actor_role: "doctor" }),
    });
  },

  setDoctorViewMode(caseId: string, mode: "doctor_cad" | "patient_presentation"): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/foundation/view`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, actor_role: "doctor" }),
    });
  },

  createCase(patientReference: string): Promise<Case> {
    return requestJson<Case>("/cases", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patient_reference: patientReference }),
    });
  },

  getCase(caseId: string): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}`);
  },

  async uploadMesh(caseId: string, arch: "upper" | "lower", file: File): Promise<Case> {
    const formData = new FormData();
    formData.append("file", file);
    return requestJson<Case>(`/cases/${caseId}/uploads?arch=${arch}`, {
      method: "POST",
      body: formData,
    });
  },

  removeMesh(caseId: string, arch: "upper" | "lower"): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}`, { method: "DELETE" });
  },

  validateMesh(caseId: string, arch: "upper" | "lower"): Promise<MeshValidationResult> {
    return requestJson<MeshValidationResult>(`/cases/${caseId}/uploads/${arch}/validate`, {
      method: "POST",
    });
  },

  previewPreparation(
    caseId: string,
    arch: "upper" | "lower",
    operation: string,
    parameters: Record<string, unknown>,
  ): Promise<Record<string, unknown>> {
    return requestJson(`/cases/${caseId}/uploads/${arch}/preparation/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operation, parameters }),
    });
  },

  applyPreparation(
    caseId: string,
    arch: "upper" | "lower",
    operation: string,
    parameters: Record<string, unknown>,
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/preparation/apply`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operation, parameters }),
    });
  },

  undoPreparation(caseId: string, arch: "upper" | "lower"): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/preparation/undo`, { method: "POST" });
  },

  resetPreparation(caseId: string, arch: "upper" | "lower"): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/preparation/reset`, { method: "POST" });
  },

  acceptPreparation(caseId: string, arch: "upper" | "lower"): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/preparation/accept`, { method: "POST" });
  },

  submitPreparationJob(
    caseId: string,
    arch: "upper" | "lower",
    operation: string,
    parameters: Record<string, unknown>,
    mode: "preview" | "apply",
  ): Promise<PreparationJob> {
    return requestJson<PreparationJob>(`/cases/${caseId}/uploads/${arch}/preparation/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operation, parameters, mode }),
    });
  },

  getPreparationJob(caseId: string, arch: "upper" | "lower", jobId: string): Promise<PreparationJob> {
    return requestJson<PreparationJob>(`/cases/${caseId}/uploads/${arch}/preparation/jobs/${jobId}`);
  },

  cancelPreparationJob(caseId: string, arch: "upper" | "lower", jobId: string): Promise<PreparationJob> {
    return requestJson<PreparationJob>(`/cases/${caseId}/uploads/${arch}/preparation/jobs/${jobId}/cancel`, {
      method: "POST",
    });
  },

  async waitForPreparationJob(
    caseId: string,
    arch: "upper" | "lower",
    jobId: string,
    onUpdate?: (job: PreparationJob) => void,
  ): Promise<PreparationJob> {
    const started = Date.now();
    while (Date.now() - started < 180000) {
      const job = await this.getPreparationJob(caseId, arch, jobId);
      onUpdate?.(job);
      if (job.state === "completed" || job.state === "failed" || job.state === "cancelled") return job;
      await new Promise((resolve) => window.setTimeout(resolve, 300));
    }
    throw new Error("Preparation job did not finish.");
  },

  getAutoScanPreparation(caseId: string): Promise<AutoScanPreparationStatus> {
    return requestJson<AutoScanPreparationStatus>(`/cases/${caseId}/scan-preparation/auto`);
  },

  startAutoScanPreparation(
    caseId: string,
    options: { retry?: boolean } = {},
  ): Promise<AutoScanPreparationStatus> {
    return requestJson<AutoScanPreparationStatus>(`/cases/${caseId}/scan-preparation/auto`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ retry: Boolean(options.retry) }),
    });
  },

  /** Download active prepared (or source) STL for viewport display. Source remains immutable server-side. */
  async downloadActivePreparedMesh(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<ArrayBuffer> {
    const response = await fetch(
      `${API_BASE_URL}/cases/${caseId}/uploads/${arch}/preparation/active-mesh`,
    );
    if (!response.ok) {
      const body = await response.text();
      throw new Error(`Prepared mesh download failed (${response.status}): ${body}`);
    }
    return response.arrayBuffer();
  },

  /** Download byte-identical uploaded geometry when explicitly reopening a saved case. */
  async downloadOriginalSourceMesh(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<{ buffer: ArrayBuffer; sha256: string }> {
    const response = await fetch(`${API_BASE_URL}/cases/${caseId}/uploads/${arch}/source-mesh`, {
      cache: "no-store",
    });
    if (!response.ok) {
      const body = await response.text();
      throw new Error(`Original ${arch} scan download failed (${response.status}): ${body}`);
    }
    if (response.headers.get("X-AlignerStudio-Geometry-Class") !== "SOURCE_UPLOAD") {
      throw new Error(`The server did not return the original ${arch} upload.`);
    }
    const sha256 = response.headers.get("X-AlignerStudio-Source-Sha256");
    if (!sha256) throw new Error(`The original ${arch} scan response has no source hash.`);
    return { buffer: await response.arrayBuffer(), sha256 };
  },

  /**
   * Verify presentation base: the active prepared mesh expressed in SOURCE_COORDINATES
   * (the frame of the segmented tooth instances), only when it is an R14.3 Product
   * Extrude. Returns null for any other base (legacy, missing, or wrong frame).
   */
  async downloadVerifyPresentationBase(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<ArrayBuffer | null> {
    const response = await fetch(
      `${API_BASE_URL}/cases/${caseId}/uploads/${arch}/preparation/active-mesh?frame=source`,
    );
    if (!response.ok) return null;
    const accepted =
      response.headers.get("X-AlignerStudio-Frame") === "SOURCE_COORDINATES" &&
      response.headers.get("X-AlignerStudio-R14-Product-Base") === "true";
    if (!accepted) return null;
    const buffer = await response.arrayBuffer();
    return buffer.byteLength > 0 ? buffer : null;
  },

  /**
   * Derived cervical-margin presentation teeth (PRESENTATION_ONLY). Null on any non-OK
   * response so Verify keeps drawing the real segmented teeth.
   */
  async getCervicalPresentation(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<CervicalPresentationPayload | null> {
    const response = await fetch(`${API_BASE_URL}/cases/${caseId}/uploads/${arch}/cervical-presentation`);
    if (!response.ok) return null;
    return (await response.json()) as CervicalPresentationPayload;
  },

  /**
   * Global gingiva presentation positions (MeshLib M7, PRESENTATION_ONLY) for the served R14.3
   * base. Null on any non-OK response so Verify keeps drawing the raw accepted base.
   */
  async getGingivaPresentation(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<GingivaPresentationPayload | null> {
    const response = await fetch(`${API_BASE_URL}/cases/${caseId}/uploads/${arch}/gingiva-presentation`);
    if (!response.ok) return null;
    return (await response.json()) as GingivaPresentationPayload;
  },

  createGingivaDesignPreview(
    caseId: string,
    arch: "upper" | "lower",
    parameters: Record<string, number> = {},
  ): Promise<import("../workspace/gingivaDesign").GingivaDesignProposalPayload> {
    return requestJson(
      `/cases/${caseId}/uploads/${arch}/gingiva-design-preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parameters),
      },
    );
  },

  createScanBaseDesignPreview(
    caseId: string,
    arch: "upper" | "lower",
    parameters: Record<string, number | boolean> = {},
  ): Promise<import("../workspace/gingivaDesign").ScanBaseDesignProposalPayload> {
    return requestJson(
      `/cases/${caseId}/uploads/${arch}/scan-base-design-preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parameters),
      },
    );
  },

  createS74ArchPreview(
    caseId: string,
    arch: "upper" | "lower",
    parameters: Record<string, number | string> = {},
  ): Promise<import("../workspace/gingivaDesign").S74ArchPreviewPayload> {
    return requestJson(
      `/cases/${caseId}/uploads/${arch}/s7-4-arch-preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parameters),
      },
    );
  },

  createScreen2ReconstructionPreview(
    caseId: string,
    arch: "upper" | "lower",
    parameters: Record<string, number | string> = {},
  ): Promise<import("../workspace/gingivaDesign").S74ArchPreviewPayload> {
    return requestJson(
      `/cases/${caseId}/uploads/${arch}/screen2-reconstruction-preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parameters),
      },
      900_000,
    );
  },

  startAutomaticReconstruction(
    caseId: string,
    arch: "upper" | "lower",
    force = false,
  ): Promise<ReconServerStatus> {
    return requestJson<ReconServerStatus>(
      `/cases/${caseId}/reconstruction/automatic/${arch}${force ? "?force=true" : ""}`,
      { method: "POST" },
    );
  },

  getAutomaticReconstruction(caseId: string, arch: "upper" | "lower"): Promise<ReconServerStatus> {
    return requestJson<ReconServerStatus>(`/cases/${caseId}/reconstruction/automatic/${arch}`);
  },

  /**
   * The rebuilt scan of one arch (PRESENTATION_ONLY, source frame). Null unless the server has a
   * current READY rebuild whose mesh matches its recorded SHA.
   */
  async downloadRebuiltScan(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<{ buffer: ArrayBuffer; sha256: string } | null> {
    const response = await fetch(`${API_BASE_URL}/cases/${caseId}/reconstruction/automatic/${arch}/mesh`, {
      cache: "no-store",
    });
    if (!response.ok) return null;
    const sha256 = response.headers.get("X-Reconstruction-Artifact-Sha256");
    if (!sha256) return null;
    const buffer = await response.arrayBuffer();
    return buffer.byteLength > 0 ? { buffer, sha256 } : null;
  },

  /** Derived tooth identity (FDI resolver) for the persisted segmentation run of one arch. */
  getToothIdentity(caseId: string, arch: "upper" | "lower"): Promise<ArchIdentityPayload> {
    return requestJson<ArchIdentityPayload>(`/cases/${caseId}/pipeline/${arch}/identity`);
  },

  /** Verify Teeth review (model proposals, doctor decisions, checks, acceptance). */
  getVerifyReview(caseId: string): Promise<VerifyReview> {
    return verifyReviewRequest<VerifyReview>(`/cases/${caseId}/verify-review`);
  },

  /** Planning-only, source-bound review used by Automatic mode after segmentation. */
  getAutomaticReviewDraft(caseId: string): Promise<AutomaticReviewDraft> {
    return verifyReviewRequest<AutomaticReviewDraft>(
      `/cases/${caseId}/verify-review/automatic-draft`,
    );
  },

  setVerifyToothDecision(
    caseId: string,
    toothInstanceId: string,
    decision: VerifyDecisionAction,
    fdi: number | null = null,
  ): Promise<VerifyReview> {
    return verifyReviewRequest<VerifyReview>(
      `/cases/${caseId}/verify-review/teeth/${encodeURIComponent(toothInstanceId)}`,
      { method: "PUT", body: JSON.stringify({ decision, fdi }) },
    );
  },

  setVerifyMissingFdi(
    caseId: string,
    arch: "upper" | "lower",
    fdi: number,
    action: "set" | "clear",
    confirmToothInstanceIds?: string[],
  ): Promise<VerifyReview> {
    return verifyReviewRequest<VerifyReview>(
      `/cases/${caseId}/verify-review/missing-fdi`,
      {
        method: "PUT",
        body: JSON.stringify({
          arch,
          fdi,
          action,
          ...(confirmToothInstanceIds ? { confirm_tooth_instance_ids: confirmToothInstanceIds } : {}),
        }),
      },
    );
  },

  acceptVerifyReview(caseId: string, reviewSha256: string): Promise<VerifyReview> {
    return verifyReviewRequest<VerifyReview>(`/cases/${caseId}/verify-review/accept`, {
      method: "POST",
      body: JSON.stringify({ review_sha256: reviewSha256 }),
    });
  },

  /** Accepted Screen 2 state for Screen 3 (rejected unless accepted and current). */
  getAcceptedVerifyReview(caseId: string): Promise<VerifyAcceptedState> {
    return verifyReviewRequest<VerifyAcceptedState>(`/cases/${caseId}/verify-review/accepted`);
  },

  submitSegmentationJob(caseId: string, arch: "upper" | "lower"): Promise<SegmentationJob> {
    return requestJson<SegmentationJob>(`/cases/${caseId}/uploads/${arch}/segmentation/jobs`, {
      method: "POST",
    });
  },

  getSegmentationJob(caseId: string, arch: "upper" | "lower", jobId: string): Promise<SegmentationJob> {
    return requestJson<SegmentationJob>(`/cases/${caseId}/uploads/${arch}/segmentation/jobs/${jobId}`);
  },

  getPhase3IdentityPreview(caseId: string, arch: "upper" | "lower"): Promise<Phase3IdentityPreviewResult> {
    return verifyReviewRequest(`/cases/${caseId}/uploads/${arch}/segmentation/phase3-preview`);
  },

  runPhase3IdentityPreview(caseId: string, arch: "upper" | "lower"): Promise<Phase3IdentityPreviewResult> {
    return verifyReviewRequest(`/cases/${caseId}/uploads/${arch}/segmentation/phase3-preview`, { method: "POST" });
  },

  decidePhase3IdentityPreview(
    caseId: string, arch: "upper" | "lower", previewId: string, decision: "retain_official" | "reject_experiment",
  ): Promise<Phase3IdentityPreviewResult> {
    return verifyReviewRequest(`/cases/${caseId}/uploads/${arch}/segmentation/phase3-preview/decision`, {
      method: "POST",
      body: JSON.stringify({ preview_id: previewId, decision }),
    });
  },

  async getPhase3IdentitySurface(caseId: string, arch: "upper" | "lower", previewId: string, signal: AbortSignal) {
    const response = await fetch(
      `${API_BASE_URL}/cases/${caseId}/uploads/${arch}/segmentation/phase3-preview/${previewId}/surface`,
      { signal },
    );
    if (!response.ok) throw new Error("The experimental comparison surface is no longer available.");
    return response.arrayBuffer();
  },

  applyStaging(
    caseId: string,
    arch: "upper" | "lower",
    payload: {
      action: string;
      staging_id?: string;
      stage_count?: number;
      stage_index?: number;
      status?: string;
      comment?: string;
      actor_role?: string;
      label?: string;
      affected_instances?: string[];
      amount?: number;
      placement_stage?: number;
      removal_stage?: number;
      instance_id?: string;
      attachment_reference?: string;
      record_id?: string;
      definition_id?: string;
      translation?: number[];
      rotation?: number[];
      width?: number;
      height?: number;
      depth?: number;
      auxiliary_type?: string;
      expected_staging_version?: number;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/staging`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyOcclusion(
    caseId: string,
    payload: {
      action: string;
      actor_role?: string;
      comment?: string;
      finding?: string;
      review_state?: string;
      bite_source_id?: string;
      source_hash?: string;
      method?: string;
      method_version?: string;
      transform_4x4?: number[][];
      evaluate_against?: string;
      stage_index?: number;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/occlusion`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyValidation(
    caseId: string,
    payload: {
      action: string;
      actor_role?: string;
      finding_id?: string;
      review_state?: string;
      comment?: string;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/validation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyRefinement(
    caseId: string,
    payload: {
      action: string;
      actor_role?: string;
      arch?: string;
      finding_id?: string;
      review_state?: string;
      comment?: string;
      instance_id?: string;
      translation?: number[];
      rotation?: number[];
      stage_index?: number;
      record_id?: string;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/refinement`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyFinalReview(
    caseId: string,
    payload: {
      action?: string;
      actor_role?: string;
      finding_id?: string;
      comment?: string;
      affected_domain?: string;
      affected_instance?: string;
      affected_stage_index?: number;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/final-review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyManufacturingPreparation(
    caseId: string,
    payload: {
      action?: string;
      actor_role?: string;
      arch?: string;
      stage_index?: number;
      offset_distance?: number;
      insertion_direction?: number[];
      artifact_ids?: string[];
      package_id?: string;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/manufacturing-preparation`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  applyTreatmentSetup(
    caseId: string,
    arch: "upper" | "lower",
    payload: {
      action: string;
      setup_id?: string;
      instance_id?: string;
      translation?: number[];
      rotation?: number[];
      control_points?: number[][];
      comment?: string;
      actor_role?: string;
      status?: string;
      label?: string;
      expected_version?: number;
      coordinate_frame?: string;
      version?: number;
      /** Path B prescription override — never silent; caller records provenance. */
      override?: boolean;
      operation?: string;
    },
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/treatment-setup`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  reviewSegmentation(
    caseId: string,
    arch: "upper" | "lower",
    action: string,
    payload: {
      instance_id?: string;
      other_instance_id?: string;
      face_indices?: number[];
      comment?: string;
      label?: string;
      fdi?: number;
      actor_role?: string;
      direction?: number[];
    } = {},
  ): Promise<Case> {
    return requestJson<Case>(`/cases/${caseId}/uploads/${arch}/segmentation/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...payload }),
    });
  },

  async waitForSegmentationJob(
    caseId: string,
    arch: "upper" | "lower",
    jobId: string,
    onUpdate?: (job: SegmentationJob) => void,
  ): Promise<SegmentationJob> {
    const started = Date.now();
    while (Date.now() - started < 180000) {
      const job = await this.getSegmentationJob(caseId, arch, jobId);
      onUpdate?.(job);
      if (job.state === "completed" || job.state === "failed" || job.state === "cancelled") return job;
      await new Promise((resolve) => window.setTimeout(resolve, 300));
    }
    throw new Error("Segmentation job did not finish.");
  },

  getLatestPipeline(caseId: string, arch: "upper" | "lower"): Promise<PersistedSegmentationRun> {
    return requestJson<PersistedSegmentationRun>(`/cases/${caseId}/pipeline/${arch}/latest`);
  },

  processPipeline(
    caseId: string,
    arch: "upper" | "lower",
    options?: {
      markers?: ReadonlyArray<{
        id: string;
        point: [number, number, number];
      }>;
    },
  ): Promise<PipelineDiagnostic> {
    const hasMarkers = Boolean(options?.markers?.length);
    return requestJson<PipelineDiagnostic>(`/cases/${caseId}/pipeline/${arch}`, {
      method: "POST",
      headers: hasMarkers ? { "Content-Type": "application/json" } : undefined,
      body: hasMarkers
        ? JSON.stringify({
            markers: options!.markers!.map((marker) => ({
              id: marker.id,
              point: marker.point,
            })),
          })
        : undefined,
    }, 900000);
  },

  generatePlan(caseId: string): Promise<TreatmentPlan> {
    return requestJson<TreatmentPlan>(`/cases/${caseId}/plan`, { method: "POST" });
  },

  startProcessing(caseId: string): Promise<ProcessingStatus> {
    return requestJson<ProcessingStatus>(`/cases/${caseId}/processing`, { method: "POST" });
  },

  cancelProcessing(caseId: string): Promise<ProcessingStatus> {
    return requestJson<ProcessingStatus>(`/cases/${caseId}/processing/cancel`, { method: "POST" });
  },

  getProcessingStatus(caseId: string): Promise<ProcessingStatus> {
    return requestJson<ProcessingStatus>(`/cases/${caseId}/processing-status`);
  },

  createEngineeringDemo(): Promise<DemoTreatmentResponse> {
    return requestJson<DemoTreatmentResponse>("/cases/demo", { method: "POST" });
  },

  /** Open the frozen V1-X doctor-demo case + TreatmentSession (no new case). */
  openV1xDoctorDemo(): Promise<DemoTreatmentResponse> {
    return requestJson<DemoTreatmentResponse>("/cases/demo/v1x");
  },

  /** UX-2R: start PRESENTATION_ONLY reconstruction rebuild job. */
  submitReconstructionJob(caseId: string): Promise<{
    job_id: string;
    case_id: string;
    state: string;
    phase: string;
    message?: string;
    progress_mode?: string;
  }> {
    return requestJson(`/cases/${caseId}/reconstruction/jobs`, { method: "POST" });
  },

  getReconstructionJob(
    caseId: string,
    jobId: string,
  ): Promise<{
    job_id: string;
    case_id: string;
    state: string;
    phase: string;
    message?: string;
    error?: { code?: string; message?: string } | null;
    result?: Record<string, unknown> | null;
  }> {
    return requestJson(`/cases/${caseId}/reconstruction/jobs/${jobId}`);
  },

  getReconstructionPresentation(caseId: string): Promise<{
    case_id: string;
    active_job: Record<string, unknown> | null;
    presentation: import("../workspace/reconstructionPresentation").ReconstructionPresentationPayload | null;
    truth_state: string;
    clinical_segmentation_unchanged: boolean;
  }> {
    return requestJson(`/cases/${caseId}/reconstruction`);
  },

  computePresentationBoundaries(
    caseId: string,
    arch: "upper" | "lower",
    variant?: string,
    markers?: number[][],
  ): Promise<Record<string, unknown>> {
    return requestJson(`/cases/${caseId}/boundaries/compute`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        arch,
        variant: variant ?? "D_harmonic_igl_isoline",
        markers: markers ?? null,
      }),
    });
  },

  submitBoundaryJob(
    caseId: string,
    payload: {
      variant?: string;
      markers_by_arch?: Partial<Record<"upper" | "lower", number[][] | null>>;
      force?: boolean;
    } = {},
  ): Promise<BoundaryJob> {
    return requestJson<BoundaryJob>(`/cases/${caseId}/boundaries/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getBoundaryJob(caseId: string, jobId: string): Promise<BoundaryJob> {
    return requestJson<BoundaryJob>(`/cases/${caseId}/boundaries/jobs/${jobId}`);
  },

  getBoundaryReview(caseId: string): Promise<BoundaryReview> {
    return requestJson<BoundaryReview>(`/cases/${caseId}/boundaries/review`);
  },

  acceptBoundaries(
    caseId: string,
    payload: {
      scope: "valid" | "items";
      items?: { arch: "upper" | "lower"; tooth_instance_id: number; fingerprint: string }[];
      via?: "accept_valid" | "accept_tooth" | "done_reviewing";
    },
  ): Promise<BoundaryAcceptResult> {
    return requestJson<BoundaryAcceptResult>(`/cases/${caseId}/boundaries/review/accept`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: [], ...payload }),
    });
  },

  editPresentationBoundary(
    caseId: string,
    payload: {
      arch: "upper" | "lower";
      tooth_instance_id: number;
      operation: "sculpt" | "smooth";
      center: [number, number, number];
      radius?: number;
      strength?: number;
    },
  ): Promise<BoundaryEditResult> {
    return requestJson<BoundaryEditResult>(`/cases/${caseId}/boundaries/edit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  getPresentationBoundaries(
    caseId: string,
    arch: "upper" | "lower",
  ): Promise<Record<string, unknown>> {
    return requestJson(`/cases/${caseId}/boundaries/${arch}`);
  },

  getTreatment(caseId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment`);
  },

  applyTreatmentEdit(
    caseId: string,
    toothNumber: number | string,
    movement: MovementSummary,
    reason?: string,
    constraint?: {
      maxAbsTranslation: number | null;
      maxAbsRotationDegrees: number | null;
      override: boolean;
    } | null,
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/edits`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...(typeof toothNumber === "string" && toothNumber.includes(":instance:")
          ? { tooth_ref: toothNumber }
          : { tooth_number: Number(toothNumber) }),
        translation_x: movement.translationX,
        translation_y: movement.translationY,
        translation_z: movement.translationZ,
        rotation: movement.rotation,
        tip: movement.tip,
        torque: movement.torque,
        angulation: movement.angulation ?? 0,
        intrusion: movement.intrusion,
        extrusion: movement.extrusion,
        locked: movement.locked ?? false,
        excluded: movement.excluded ?? false,
        ...(reason ? { reason } : {}),
        ...constraintBody(constraint),
      }),
    });
  },

  resetTreatmentTooth(caseId: string, toothNumber: number | string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/reset`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
        typeof toothNumber === "string" && toothNumber.includes(":instance:")
          ? { tooth_ref: toothNumber }
          : { tooth_number: Number(toothNumber) },
      ),
    });
  },

  resetAllTreatmentEdits(caseId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/reset-all`, {
      method: "POST",
    });
  },

  recalculateTreatment(caseId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/recalculate`, {
      method: "POST",
    });
  },

  applyTreatmentEditsBatch(
    caseId: string,
    edits: Array<{ toothNumber: number | string; movement: MovementSummary }>,
    reason?: string,
    constraint?: {
      maxAbsTranslation: number | null;
      maxAbsRotationDegrees: number | null;
      override: boolean;
    } | null,
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/edits/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        reason,
        ...constraintBody(constraint),
        edits: edits.map(({ toothNumber, movement }) => ({
          ...(typeof toothNumber === "string" && toothNumber.includes(":instance:")
            ? { tooth_ref: toothNumber }
            : { tooth_number: Number(toothNumber) }),
          translation_x: movement.translationX,
          translation_y: movement.translationY,
          translation_z: movement.translationZ,
          rotation: movement.rotation,
          tip: movement.tip,
          torque: movement.torque,
          angulation: movement.angulation ?? 0,
          intrusion: movement.intrusion,
          extrusion: movement.extrusion,
          locked: movement.locked ?? false,
          excluded: movement.excluded ?? false,
        })),
      }),
    });
  },

  listTreatmentVersions(caseId: string): Promise<{ versions: TreatmentSetupVersionMeta[] }> {
    return requestJson(`/cases/${caseId}/treatment/versions`);
  },

  saveTreatmentVersion(
    caseId: string,
    description = "",
    authorSource = "doctor",
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/versions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description, author_source: authorSource }),
    });
  },

  restoreTreatmentVersion(caseId: string, versionId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/versions/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ version_id: versionId }),
    });
  },

  compareTreatmentVersions(
    caseId: string,
    leftVersionId: string,
    rightVersionId: string,
  ): Promise<TreatmentSetupComparison> {
    return requestJson(`/cases/${caseId}/treatment/versions/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        left_version_id: leftVersionId,
        right_version_id: rightVersionId,
      }),
    });
  },

  regenerateStaging(
    caseId: string,
    description = "",
    authorSource = "doctor",
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/staging/regenerate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description, author_source: authorSource }),
    });
  },

  saveStagingVersion(
    caseId: string,
    description = "",
    authorSource = "doctor",
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/staging/versions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description, author_source: authorSource }),
    });
  },

  listStagingVersions(caseId: string): Promise<{ versions: Array<Record<string, unknown>> }> {
    return requestJson(`/cases/${caseId}/treatment/staging/versions`);
  },

  restoreStagingVersion(caseId: string, stagingVersionId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/staging/versions/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ staging_version_id: stagingVersionId }),
    });
  },

  setIPRStatus(caseId: string, siteId: string, status: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(
      `/cases/${caseId}/treatment/proposals/ipr/${encodeURIComponent(siteId)}/status`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      },
    );
  },

  modifyIPRAmount(caseId: string, siteId: string, amount: number): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(
      `/cases/${caseId}/treatment/proposals/ipr/${encodeURIComponent(siteId)}/amount`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ amount }),
      },
    );
  },

  setAttachmentStatus(caseId: string, siteId: string, status: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(
      `/cases/${caseId}/treatment/proposals/attachments/${encodeURIComponent(siteId)}/status`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      },
    );
  },

  resetTreatmentProposals(caseId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/proposals/reset`, {
      method: "POST",
    });
  },

  selectSetupAlternative(caseId: string, alternativeId: string): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/treatment/setup-alternatives/select`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alternative_id: alternativeId }),
    });
  },

  getPlanningIntelligence(caseId: string): Promise<Record<string, unknown>> {
    return requestJson<Record<string, unknown>>(
      `/cases/${caseId}/treatment/planning-intelligence`,
    );
  },

  getDentalIntelligence(caseId: string): Promise<CaseDentalIntelligencePayload> {
    return requestJson<CaseDentalIntelligencePayload>(`/cases/${caseId}/dental-intelligence`);
  },

  rebuildDentalIntelligence(caseId: string): Promise<CaseDentalIntelligencePayload> {
    return requestJson<CaseDentalIntelligencePayload>(
      `/cases/${caseId}/dental-intelligence/rebuild`,
      { method: "POST" },
    );
  },

  verifyExport(caseId: string): Promise<Record<string, unknown>> {
    return requestJson<Record<string, unknown>>(`/cases/${caseId}/export/verify`, {
      method: "POST",
    });
  },

  reopenExport(caseId: string): Promise<Record<string, unknown>> {
    return requestJson<Record<string, unknown>>(`/cases/${caseId}/export/reopen`, {
      method: "POST",
    });
  },

  selectProductionSource(
    caseId: string,
    body: { stage_index?: number | null; source_kind?: string },
  ): Promise<ReviewBundle> {
    return requestJson<ReviewBundle>(`/cases/${caseId}/production/source`, {
      method: "POST",
      body: JSON.stringify(body),
    });
  },

  async exportTreatment(caseId: string): Promise<ExportDownload> {
    const response = await fetch(`${API_BASE_URL}/cases/${caseId}/export`, { method: "POST" });
    if (!response.ok)
      throw new Error(`Export failed (${response.status}): ${await response.text()}`);
    const disposition = response.headers.get("Content-Disposition") ?? "";
    const filename = disposition.match(/filename="?([^";]+)"?/)?.[1] ?? "alignerstudio-export.zip";
    const manifestHeader = response.headers.get("X-AlignerStudio-Manifest");
    return {
      blob: await response.blob(),
      manifest: manifestHeader ? (JSON.parse(manifestHeader) as Record<string, unknown>) : null,
      filename,
    };
  },
};
