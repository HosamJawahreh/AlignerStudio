/**
 * Typed client for the Screen 3 treatment API v2. It talks to
 * `/cases/{case_id}/treatment/v2` only; no legacy treatment route is reachable from here.
 *
 * Mutations are retried once after a network failure (no HTTP response). That is safe
 * because a version id excludes its timestamp: re-sending an identical request from the
 * same base returns the already committed version with `idempotent: true`.
 */

import type {
  ApiErrorDetail,
  AbsentToothConfirmationRequest,
  Arch,
  BaseVersionRequest,
  BatchEditRequest,
  CompareDocument,
  ClinicalReportDocument,
  CreateSessionRequest,
  EditResult,
  FramesDocument,
  GeometryManifest,
  HistoryDocument,
  IncrementEditRequest,
  NumericEditRequest,
  PlanDocument,
  ResetRequest,
  RestoreRequest,
  RoleEditRequest,
  SessionSummary,
  SingleStageDocument,
  StagingLimitsEditRequest,
  StagingDocument,
  StagingRegenerateResult,
  ToothPoseDocument,
  ToothStatusEditRequest,
  TimingWindowsEditRequest,
  ValidationDocument,
  ValidationRequest,
} from "./types";

export const DEFAULT_API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

/** Static arch surface in case space S (float32 positions, uint32 triangle indices). */
export interface ArchContextGeometry {
  arch: Arch;
  positions: Float32Array;
  index: Uint32Array;
  /** First face of an appended derived base, so the viewport can render it separately. */
  baseFaceStart?: number;
  /** Demo shell gate. Clinical context leaves this unset. */
  shellStatus?: string;
  /** Which presentation shell was served. Clinical context leaves this unset. */
  shellSource?: string;
}

/** Body: uint32 LE vertex count, uint32 LE face count, positions, then faces. */
export function decodeArchContext(arch: Arch, buffer: ArrayBuffer): ArchContextGeometry | null {
  if (buffer.byteLength < 8) return null;
  const view = new DataView(buffer);
  const vertices = view.getUint32(0, true);
  const faces = view.getUint32(4, true);
  if (vertices === 0 || faces === 0 || 8 + 12 * vertices + 12 * faces !== buffer.byteLength) {
    return null;
  }
  const positions = new Float32Array(buffer.slice(8, 8 + 12 * vertices));
  const index = new Uint32Array(buffer.slice(8 + 12 * vertices));
  for (let i = 0; i < index.length; i += 1) if (index[i] >= vertices) return null;
  return { arch, positions, index };
}

export class Screen3ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: ApiErrorDetail;

  constructor(status: number, detail: ApiErrorDetail) {
    super(detail.message || detail.code);
    this.name = "Screen3ApiError";
    this.status = status;
    this.code = detail.code;
    this.detail = detail;
  }
}

export function isVersionConflict(error: unknown): error is Screen3ApiError {
  return error instanceof Screen3ApiError && error.code === "version_conflict";
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface Screen3ApiOptions {
  caseId: string;
  baseUrl?: string;
  fetch?: FetchLike;
}

export function treatmentV2Prefix(caseId: string): string {
  if (!caseId) throw new Error("case_id_required");
  return `/cases/${encodeURIComponent(caseId)}/treatment/v2`;
}

const SHA256 = /^[0-9a-f]{64}$/;

function safeDecode(value: string): string | null {
  try {
    return decodeURIComponent(value);
  } catch {
    return null;
  }
}

async function errorDetail(response: Response): Promise<ApiErrorDetail> {
  const fallback = { code: `http_${response.status}`, message: response.statusText || "" };
  try {
    const body = (await response.json()) as { detail?: unknown };
    const detail = body?.detail;
    if (
      detail &&
      typeof detail === "object" &&
      typeof (detail as ApiErrorDetail).code === "string"
    ) {
      return detail as ApiErrorDetail;
    }
    if (typeof detail === "string") return { code: fallback.code, message: detail };
    if (Array.isArray(detail))
      return { code: "request_invalid", message: "request_invalid", errors: detail };
  } catch {
    // Non-JSON error body: keep the HTTP status code.
  }
  return fallback;
}

export interface Screen3Api {
  readonly caseId: string;
  readonly prefix: string;
  getSession(): Promise<SessionSummary>;
  createSession(body: CreateSessionRequest): Promise<SessionSummary>;
  getGeometryManifest(): Promise<GeometryManifest>;
  getGeometryBlob(
    manifest: Pick<GeometryManifest, "blob_url" | "blob_sha256">,
  ): Promise<ArrayBuffer>;
  /** Presentation-only gingiva/arch surface of one arch; `null` when unavailable. */
  getArchContext(arch: Arch, prepare?: boolean): Promise<ArchContextGeometry | null>;
  getFrames(): Promise<FramesDocument>;
  getPlan(versionId?: string): Promise<PlanDocument>;
  getToothPose(toothRef: string, versionId?: string): Promise<ToothPoseDocument>;
  numericEdit(body: NumericEditRequest): Promise<EditResult>;
  incrementEdit(body: IncrementEditRequest): Promise<EditResult>;
  roleEdit(body: RoleEditRequest): Promise<EditResult>;
  timingWindowsEdit(body: TimingWindowsEditRequest): Promise<EditResult>;
  stagingLimitsEdit(body: StagingLimitsEditRequest): Promise<EditResult>;
  toothStatusEdit(body: ToothStatusEditRequest): Promise<EditResult>;
  confirmAbsentTooth(body: AbsentToothConfirmationRequest): Promise<EditResult>;
  batchEdit(body: BatchEditRequest): Promise<EditResult>;
  reset(body: ResetRequest): Promise<EditResult>;
  regenerateStaging(body: BaseVersionRequest): Promise<StagingRegenerateResult>;
  getStaging(versionId?: string): Promise<StagingDocument>;
  getStage(stageId: string, versionId?: string): Promise<SingleStageDocument>;
  getHistory(): Promise<HistoryDocument>;
  restore(body: RestoreRequest): Promise<EditResult>;
  undo(body: BaseVersionRequest): Promise<EditResult>;
  redo(body: BaseVersionRequest): Promise<EditResult>;
  compare(a: string, b: string): Promise<CompareDocument>;
  submitValidation(body: ValidationRequest): Promise<ValidationDocument>;
  getValidation(stagingId?: string): Promise<ValidationDocument>;
  getClinicalReport(expectedVersionId?: string): Promise<ClinicalReportDocument>;
  getClinicalReportHtml(expectedVersionId?: string): Promise<Blob>;
  /** Ask the treatment v2 route whether this revision may be exported. */
  authorizeExport(): Promise<ExportAuthorization>;
  /** Download a server-generated package for one exact plan revision and stage selection. */
  exportPackage(expectedVersionId: string, stageIndexes: number[]): Promise<Blob>;
}

export interface ExportAuthorization {
  allowed: boolean;
  reason: string | null;
  message: string;
  case_id: string;
  session_id: string;
  version_id: string;
  staging_id: string | null;
  stage_indexes: number[];
  clinical_acceptance: false;
  package_generated: false;
}

export function createScreen3Api(options: Screen3ApiOptions): Screen3Api {
  const prefix = treatmentV2Prefix(options.caseId);
  const baseUrl = (options.baseUrl ?? DEFAULT_API_BASE_URL).replace(/\/+$/, "");
  const doFetch: FetchLike = options.fetch ?? ((input, init) => fetch(input, init));

  const send = async (path: string, init: RequestInit, retries: number): Promise<Response> => {
    for (let attempt = 0; ; attempt += 1) {
      try {
        return await doFetch(`${baseUrl}${path}`, init);
      } catch (error) {
        if (attempt >= retries) {
          throw new Screen3ApiError(0, {
            code: "network_error",
            message: error instanceof Error ? error.message : "network_error",
          });
        }
      }
    }
  };

  const json = async <T>(response: Response): Promise<T> => {
    if (!response.ok) throw new Screen3ApiError(response.status, await errorDetail(response));
    return (await response.json()) as T;
  };

  const get = async <T>(
    path: string,
    query: Record<string, string | undefined> = {},
  ): Promise<T> => {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query))
      if (value !== undefined) params.set(key, value);
    const search = params.toString();
    const response = await send(
      `${prefix}${path}${search ? `?${search}` : ""}`,
      { method: "GET" },
      0,
    );
    return json<T>(response);
  };

  const post = async <T>(path: string, body: unknown): Promise<T> => {
    const response = await send(
      `${prefix}${path}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
      1,
    );
    return json<T>(response);
  };

  return {
    caseId: options.caseId,
    prefix,
    getSession: () => get("/session"),
    createSession: (body) => post("/session", body),
    getGeometryManifest: () => get("/geometry/manifest"),
    async getGeometryBlob(manifest) {
      const expected = `${prefix}/geometry/blob?blob_sha256=${manifest.blob_sha256}`;
      const decoded = safeDecode(manifest.blob_url);
      const sameUrl = decoded !== null && decoded === safeDecode(expected);
      if (!SHA256.test(manifest.blob_sha256) || !sameUrl) {
        throw new Screen3ApiError(0, { code: "geometry_manifest_invalid", message: "blob_url" });
      }
      const response = await send(manifest.blob_url, { method: "GET" }, 0);
      if (!response.ok) throw new Screen3ApiError(response.status, await errorDetail(response));
      return response.arrayBuffer();
    },
    async getArchContext(arch, prepare = false) {
      const response = await send(
        `${prefix}/geometry/context/${arch}${prepare ? "?prepare=true" : ""}`,
        { method: "GET" },
        0,
      );
      if (response.status === 404) return null;
      if (!response.ok) throw new Screen3ApiError(response.status, await errorDetail(response));
      return decodeArchContext(arch, await response.arrayBuffer());
    },
    getFrames: () => get("/frames"),
    getPlan: (versionId) => get("/plan", { version_id: versionId }),
    getToothPose: (toothRef, versionId) =>
      get(`/teeth/${encodeURIComponent(toothRef)}/pose`, { version_id: versionId }),
    numericEdit: (body) => post("/edits/numeric", body),
    incrementEdit: (body) => post("/edits/increment", body),
    roleEdit: (body) => post("/edits/role", body),
    timingWindowsEdit: (body) => post("/edits/timing-windows", body),
    stagingLimitsEdit: (body) => post("/edits/staging-limits", body),
    toothStatusEdit: (body) => post("/edits/tooth-status", body),
    confirmAbsentTooth: (body) => post("/edits/absent-tooth", body),
    batchEdit: (body) => post("/edits/batch", body),
    reset: (body) => post("/edits/reset", body),
    regenerateStaging: (body) => post("/staging", body),
    getStaging: (versionId) => get("/staging", { version_id: versionId }),
    getStage: (stageId, versionId) =>
      get(`/stages/${encodeURIComponent(stageId)}`, { version_id: versionId }),
    getHistory: () => get("/history"),
    restore: (body) => post("/history/restore", body),
    undo: (body) => post("/history/undo", body),
    redo: (body) => post("/history/redo", body),
    compare: (a, b) => get("/history/compare", { a, b }),
    submitValidation: (body) => post("/validation", body),
    getValidation: (stagingId) => get("/validation", { staging_id: stagingId }),
    getClinicalReport: (expectedVersionId) =>
      get("/report", { expected_version_id: expectedVersionId }),
    async getClinicalReportHtml(expectedVersionId) {
      const params = expectedVersionId
        ? `?expected_version_id=${encodeURIComponent(expectedVersionId)}`
        : "";
      const response = await send(`${prefix}/report.html${params}`, { method: "GET" }, 0);
      if (!response.ok) throw new Screen3ApiError(response.status, await errorDetail(response));
      return response.blob();
    },
    authorizeExport: () => post("/export", {}),
    async exportPackage(expectedVersionId, stageIndexes) {
      const response = await send(
        `${prefix}/export/package`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            expected_version_id: expectedVersionId,
            stage_indexes: stageIndexes,
          }),
        },
        0,
      );
      if (!response.ok) throw new Screen3ApiError(response.status, await errorDetail(response));
      if (!response.headers.get("Content-Type")?.toLowerCase().startsWith("application/zip")) {
        throw new Screen3ApiError(0, {
          code: "export_package_invalid",
          message: "The export response was not a ZIP package.",
        });
      }
      return response.blob();
    },
  };
}
