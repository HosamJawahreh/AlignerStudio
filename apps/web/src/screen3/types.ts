/**
 * Wire types of the Screen 3 treatment API v2 (`/cases/{case_id}/treatment/v2`).
 *
 * Shapes follow `services/api/app/routers/treatment_v2.py`; the recorded fixture
 * `tests/fixtures/screen3/api_v2_contract.json` is checked against the live API.
 * Poses are quaternion + translation about a fixed pivot (tooth-pose/1, case space S, mm).
 * Clinical DOFs only ever arrive from the server as derived views; there is no Euler,
 * yaw or display-space field anywhere in this contract.
 */

export type Sha256 = string;
export type ToothRef = string;
export type Arch = "upper" | "lower";
export type ToothRole = "ACTIVE" | "PASSIVE" | "LOCKED" | "EXCLUDED";
export type AssignableRole = "ACTIVE" | "PASSIVE" | "LOCKED";
export type ToothStatusValue = "EXISTING" | "MISSING" | "PLANNED_EXTRACTION";
export type ToothStatusChangeValue = "EXISTING" | "PLANNED_EXTRACTION";
export type SessionState = "NONE" | "LOADED" | "UNSUPPORTED_FORMAT" | "UNREADABLE";
export type SessionStatus = "ACTIVE" | "STALE_SOURCE" | "SUPERSEDED";
export type FrameStatus = "ESTABLISHED" | "REQUIRES_REVIEW" | string;
export type DofsState = "DERIVED" | "OUT_OF_RANGE" | "NOT_AVAILABLE";
export type TruthLabel = "COMPUTED" | "PROPOSED";
export type ValidationJobState = "NONE" | "PENDING" | "RUNNING" | "COMPLETE" | "FAILED" | "STALE";
export type QuatWire = [number, number, number, number];
export type Vec3Wire = [number, number, number];
/** One stage pose `[w, x, y, z, tx, ty, tz]` in `tooth_order`. */
export type PoseVector = [number, number, number, number, number, number, number];

export interface ClinicalLabels {
  clinically_verified: false;
  clinical_validation?: string;
}

export interface ConventionConfig {
  config_id: Sha256;
  rotation_sign: number;
  rotation_sign_status: string;
  l0_delta_semantics_status: string;
  stage_limit_translation_mm: number;
  stage_limit_rotation_deg: number;
  stage_limit_vertex_mm: number | null;
  stage_limits_clinical_limit: false;
  timing_mode: string;
  timing_status: string;
  source: string;
  schema: string;
  clinical_dof_convention: string;
}

export interface Author {
  kind: "doctor" | "engine" | "system";
  actor_id: string | null;
  engine: string | null;
}

export interface VersionView {
  version_id: Sha256;
  parent_version_id: Sha256 | null;
  created_at: string;
  author: Author;
  operation: string;
  description: string;
  pose_set_hash: Sha256;
  convention_config_id: Sha256;
  is_head: boolean;
  truth_label: TruthLabel;
}

export interface StagingSummary {
  state: "CURRENT" | "NOT_CURRENT" | "MISSING";
  staging_id: Sha256 | null;
  version_id: Sha256 | null;
  session_id?: Sha256;
  pose_set_hash?: Sha256;
  convention_config_id?: Sha256;
  algorithm?: string;
  stage_count?: number;
  first_stage_id?: string;
  last_stage_id?: string;
  tooth_order?: ToothRef[];
  excluded?: ToothRef[];
  required_stages?: Record<ToothRef, number>;
  limits?: Record<string, unknown>;
  timing?: Record<string, unknown>;
  truth_label?: TruthLabel;
  clinically_verified?: false;
}

export interface ValidationState {
  state: ValidationJobState;
  staging_id: Sha256 | null;
  job_id?: Sha256;
  job_state?: ValidationJobState;
  current?: boolean;
  version_id?: Sha256;
  head_version_id?: Sha256;
  head_staging_id?: Sha256 | null;
  session_status?: SessionStatus;
  stage_count?: number;
  submitted_at?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  runtime_ms?: number | null;
  budget_ms?: number;
  slow?: boolean | null;
  error?: ValidationJobError | null;
  has_result?: boolean;
  reason?: string;
  session_id?: Sha256;
  clinical_limit: false;
}

export interface ValidationJobError {
  code: string;
  message: string;
  technical?: string;
}

/** One tooth pair reported by the unchanged `GeometricValidationEngine` (tooth refs). */
export interface ValidationPair {
  tooth_a: ToothRef;
  tooth_b: ToothRef;
  measured_depth?: number;
  measured_distance?: number;
}

/** Findings of one stage, linked by `stage_id` (`<staging_id>:<index>`). */
export interface ValidationFinding {
  stage_id: string;
  stage_index?: number;
  /** The validator's own stage status (`pass` / `warning` / `error` / `invalid`). */
  status?: string;
  pairs_evaluated?: number;
  collisions: ValidationPair[];
  contacts?: ValidationPair[];
  proximity_warnings?: ValidationPair[];
  errors?: string[];
}

export interface ValidationDocument extends ValidationState {
  findings_by_stage: ValidationFinding[] | null;
  thresholds_mm: { proximity: number; contact: number; collision: number };
  thresholds_label: "ENGINEERING";
  scope: string;
  clinically_verified: false;
}

export interface SessionSummary extends ClinicalLabels {
  api_version: string;
  case_id: string;
  state: SessionState;
  status: SessionStatus | null;
  status_reasons: string[];
  legacy_session_present: boolean;
  session_id: Sha256 | null;
  head_version_id: Sha256 | null;
  mutations_allowed: boolean;
  format_version?: number;
  created_at?: string;
  acceptance_kind?: string;
  source?: Record<string, unknown> & { review_sha256?: Sha256 };
  head_version?: VersionView;
  version_count?: number;
  undo_available?: boolean;
  redo_available?: boolean;
  conventions?: { current: ConventionConfig; known_config_ids: Sha256[] };
  crown_count?: number;
  teeth_requiring_review?: ToothRef[];
  teeth_by_role?: Record<ToothRole, ToothRef[]>;
  staging_state?: StagingSummary;
  validation_state?: ValidationState;
  /** Present on `POST /session` only. */
  created?: boolean;
}

export interface PoseDocument {
  pivot_mm: Vec3Wire;
  rotation_wxyz: QuatWire;
  translation_mm: Vec3Wire;
  convention: string;
}

export interface ClinicalDofsInput {
  mesial_mm: number;
  facial_mm: number;
  extrusion_mm: number;
  tip_deg: number;
  torque_deg: number;
  rotation_deg: number;
}

/** Server-derived DOF view; never computed or stored as authority in the client. */
export interface DerivedDofs extends ClinicalDofsInput {
  convention_config_id: Sha256;
  convention: string;
}

export interface ToothStatusRecord {
  fdi_number: number;
  status: ToothStatusChangeValue;
  provenance: "real" | "generated" | "experimental" | "clinically_reviewed";
  author: Author | null;
  revision_id: Sha256;
  updated_at: string;
  identity_source: "accepted_verify_teeth";
  geometry_present: true;
}

export interface AbsentToothRecord {
  fdi_number: number;
  status: "MISSING";
  provenance: "clinically_reviewed";
  doctor_confirmed: true;
  author: Author;
  revision_id: Sha256;
  updated_at: string;
  identity_source: "doctor_confirmed_absent";
  geometry_present: false;
}

export interface ExtractionSpaceContextItem {
  fdi_number: number;
  tooth_status: "MISSING" | "PLANNED_EXTRACTION";
  space_state: "EXISTING_ABSENT" | "PLANNED";
  provenance: "clinically_reviewed";
  doctor_confirmed: true;
  author: Author;
  identity_source: "accepted_verify_teeth" | "doctor_confirmed_absent";
  geometry_present: boolean;
  source_revision_id: Sha256;
  revision_id: Sha256;
  measurement: {
    state: "UNAVAILABLE";
    value_mm: null;
    reason_code: "validated_extraction_space_measurement_unavailable";
  };
}

export interface ExtractionSpaceContext {
  revision_id: Sha256;
  movement_effect: "CONTEXT_ONLY";
  movement_changes_applied: false;
  items: ExtractionSpaceContextItem[];
}

export interface ScanBaseEditingOperation {
  id: "crop" | "boundary" | "height" | "offset" | "hollow" | "refine";
  label: string;
  state: "BLOCKED";
  implementation_state: "NOT_IMPLEMENTED";
  parameter_state: "NOT_CONFIGURABLE";
  parameters: [];
  reason_code: "editable_base_geometry_not_available";
}

export interface ScanBaseEditingContext {
  session_id: Sha256;
  revision_id: Sha256;
  geometry_state: "UNAVAILABLE";
  capability_reporting_state: "IMPLEMENTED";
  base_region_state: "BLOCKED";
  geometry_operations_state: "NOT_IMPLEMENTED";
  available_operations: [];
  preview_available: false;
  commit_available: false;
  validation_state: "NOT_RUN";
  original_scan_modified: false;
  tooth_geometry_modified: false;
  configured_parameters: [];
  generated_geometry: null;
  blocker_code: "editable_base_geometry_not_available";
  blocker_message: string;
  operations: ScanBaseEditingOperation[];
}

export interface ToothView {
  tooth_ref: ToothRef;
  arch: Arch;
  /** From the Screen 2 acceptance only; null when not accepted. */
  accepted_fdi: number | null;
  /** Null unless this tooth has an accepted FDI identity. */
  status?: ToothStatusRecord | null;
  /** Neutral label for the isolated demo workspace. Absent on clinical plans. */
  demo_label?: string;
  /** Chart order for the isolated demo workspace. Absent on clinical plans. */
  demo_chart_index?: number;
  role: ToothRole;
  role_source: string;
  pose_editable: boolean;
  frame_id: Sha256 | null;
  frame_status: FrameStatus | null;
  requires_review: boolean;
  crown_binding_sha256: Sha256;
  pose: PoseDocument;
  dofs: DerivedDofs | null;
  dofs_state: DofsState;
  dofs_are_derived: true;
  out_of_range: Record<string, unknown> | null;
  authored: Record<string, unknown> | null;
  timing_window: [number, number] | null;
}

export interface PlanDocument extends VersionView, ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  acceptance_kind: string;
  head_version_id: Sha256;
  payload: Record<string, unknown>;
  convention_config: ConventionConfig;
  dofs_are_derived: true;
  teeth: ToothView[];
  tooth_statuses?: ToothStatusRecord[];
  absent_teeth?: AbsentToothRecord[];
  extraction_space_context?: ExtractionSpaceContext;
  scan_base_editing?: ScanBaseEditingContext;
}

export interface ToothPoseDocument extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  head_version_id: Sha256;
  version_id: Sha256;
  convention_config: ConventionConfig;
  tooth: ToothView;
}

export interface FrameGate {
  name: string;
  value: number | null;
  threshold: number | null;
  passed: boolean;
  effect: string;
}

export interface ToothFrameDocument {
  frame_id: Sha256;
  tooth_ref: ToothRef;
  arch_frame_id: Sha256;
  level: string;
  origin_mm: Vec3Wire;
  /** The frame axes x, y (facial), z (occlusal) in S, i.e. the columns of `F`; mesial = m·x. */
  axes: [Vec3Wire, Vec3Wire, Vec3Wire];
  mesial_sign: number;
  quadrant: number;
  status: FrameStatus;
  gates: FrameGate[];
  crown_binding_sha256: Sha256;
  method: string;
}

export interface FramesDocument extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  coordinate_space: "S";
  units: "mm";
  arch_frames: Record<string, Record<string, unknown> & { arch_frame_id: Sha256; arch: Arch }>;
  tooth_frames: Record<ToothRef, ToothFrameDocument>;
  excluded_context: {
    tooth_ref: ToothRef;
    frame_id: Sha256 | null;
    pivot_mm: Vec3Wire;
    role: ToothRole;
    role_source: string;
  }[];
  teeth_requiring_review: ToothRef[];
  truth_label: TruthLabel;
}

export interface StageDocument {
  stage_id: string;
  index: number;
  parent_stage_id: string | null;
  factors: number[];
  poses: PoseVector[];
}

export interface StagingDocument {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  head_version_id: Sha256;
  is_head_version: boolean;
  coordinate_space: "S";
  units: "mm";
  pose_encoding: string[];
  geometry_included: false;
  convention_config: ConventionConfig;
  staging_id: Sha256;
  version_id: Sha256;
  pose_set_hash: Sha256;
  convention_config_id: Sha256;
  algorithm: string;
  stage_count: number;
  first_stage_id: string;
  last_stage_id: string;
  tooth_order: ToothRef[];
  excluded: ToothRef[];
  required_stages: Record<ToothRef, number>;
  limits: Record<string, unknown>;
  timing: Record<string, unknown>;
  truth_label: TruthLabel;
  clinically_verified: false;
  roles: ToothRole[];
  pivots_mm: Vec3Wire[];
  stages: StageDocument[];
}

export interface TimingWindowAssignment {
  tooth_ref: ToothRef;
  timing_window: [number, number] | null;
}

export interface TimingWindowsEditRequest {
  base_version_id: Sha256;
  windows: TimingWindowAssignment[];
}

export interface StagingLimitsEditRequest {
  base_version_id: Sha256;
  translation_mm: number;
  rotation_deg: number;
  vertex_mm: number | null;
}

export interface SingleStageDocument extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  head_version_id: Sha256;
  staging_id: Sha256;
  version_id: Sha256;
  is_head_version: boolean;
  stage_count: number;
  stage_id: string;
  index: number;
  parent_stage_id: string | null;
  tooth_order: ToothRef[];
  pivots_mm: Vec3Wire[];
  pose_encoding: string[];
  poses: PoseVector[];
  factors: number[];
  geometry_included: false;
  truth_label: TruthLabel;
}

export interface EditResult extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  head_version_id: Sha256;
  idempotent: boolean;
  version: VersionView;
  changed_teeth: ToothView[];
  undo_available: boolean;
  redo_available: boolean;
  convention_config: ConventionConfig;
  staging: StagingSummary;
  validation_state: ValidationState;
}

export interface ToothStatusEditRequest extends BaseVersionRequest {
  fdi_number: number;
  status: ToothStatusChangeValue;
}

export interface AbsentToothConfirmationRequest extends BaseVersionRequest {
  fdi_number: number;
  doctor_confirmed: true;
}

export interface StagingRegenerateResult extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  head_version_id: Sha256;
  regenerated: boolean;
  summary_updated: boolean;
  staging: StagingSummary;
  validation_state: ValidationState;
}

export interface HistoryDocument {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  head_version_id: Sha256;
  undo_available: boolean;
  redo_available: boolean;
  source_review_sha256: Sha256 | null;
  versions: VersionView[];
}

export interface CompareTooth {
  tooth_ref: ToothRef;
  role_a: ToothRole | null;
  role_b: ToothRole | null;
  changed: boolean;
  rotation_delta_deg: number | null;
  translation_delta_mm: Vec3Wire | null;
  translation_delta_norm_mm: number | null;
  dofs_a: DerivedDofs | null;
  dofs_b: DerivedDofs | null;
  dofs_delta: ClinicalDofsInput | null;
  [key: string]: unknown;
}

export interface CompareDocument extends ClinicalLabels {
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  version_a: Sha256;
  version_b: Sha256;
  convention_config_id: Sha256;
  dofs_are_derived: true;
  changed_teeth: ToothRef[];
  teeth: CompareTooth[];
}

export interface ManifestCrown {
  tooth_ref: ToothRef;
  crown_binding_sha256: Sha256;
  vertex_count: number;
  face_count: number;
  byte_offset: number;
  byte_length: number;
  vertices_byte_offset: number;
  vertices_byte_length: number;
  faces_byte_offset: number;
  faces_byte_length: number;
  arch: Arch;
  role_at_stage0: string;
  accepted_fdi: number | null;
  url: string;
}

export interface ClinicalReportDocument {
  schema: "alignerstudio-clinical-report/1";
  report_version: string;
  provenance: "generated";
  case_id: string;
  session_id: Sha256;
  generated_at: string;
  source_revision_id: Sha256;
  session_status: SessionStatus;
  report_status: "CURRENT_GENERATED_NOT_CLINICALLY_APPROVED";
  clinical_acceptance: false;
  report_sha256: Sha256;
  [key: string]: unknown;
}

export interface GeometryManifest {
  schema: "screen3-geometry-manifest/1";
  case_id: string;
  session_id: Sha256;
  session_status: SessionStatus;
  coordinate_space: "S";
  units: "mm";
  byte_order: "little";
  vertex_dtype: "float32";
  face_dtype: "uint32";
  vertex_components: 3;
  face_components: 3;
  order: string;
  crown_hash: { algorithm: "sha256"; input: string };
  immutable: true;
  stage_transport: "pose_only";
  screen2_final_case_manifest_sha256?: Sha256 | null;
  screen2_automatic_draft_sha256?: Sha256 | null;
  blob_sha256: Sha256;
  blob_byte_length: number;
  blob_url: string;
  crowns: ManifestCrown[];
}

// ---------------------------------------------------------------------------------------
// Requests (mirror the server's extra="forbid" models)
// ---------------------------------------------------------------------------------------

export interface CreateSessionRequest {
  expected_review_sha256?: string;
  declared_units: "mm";
  units_declared_by: "doctor" | "system";
  handoff_mode?: "automatic_review";
  replace_existing: boolean;
}

export interface NumericEditRequest {
  base_version_id: Sha256;
  tooth_ref: ToothRef;
  dofs: ClinicalDofsInput;
  convention_config_id: Sha256;
}

export type IncrementSource = "gizmo" | "nudge";

export interface IncrementEditRequest {
  base_version_id: Sha256;
  tooth_ref: ToothRef;
  frame: "CURRENT_TOOTH_FRAME";
  rotation_wxyz: QuatWire;
  translation_mm: Vec3Wire;
  source: IncrementSource;
}

export interface RoleEditRequest {
  base_version_id: Sha256;
  tooth_ref: ToothRef;
  role: AssignableRole;
}

export type ResetTargets = "ALL" | ToothRef[];

export interface ResetRequest {
  base_version_id: Sha256;
  tooth_refs: ResetTargets;
}

export type BatchItem =
  | { kind: "numeric"; tooth_ref: ToothRef; dofs: ClinicalDofsInput; convention_config_id: Sha256 }
  | {
      kind: "increment";
      tooth_ref: ToothRef;
      frame: "CURRENT_TOOTH_FRAME";
      rotation_wxyz: QuatWire;
      translation_mm: Vec3Wire;
      source: IncrementSource;
    }
  | { kind: "role"; tooth_ref: ToothRef; role: AssignableRole }
  | { kind: "reset"; tooth_refs: ResetTargets };

export interface BatchEditRequest {
  base_version_id: Sha256;
  items: BatchItem[];
  description?: string;
}

export interface BaseVersionRequest {
  base_version_id: Sha256;
}

export interface RestoreRequest {
  base_version_id: Sha256;
  target_version_id: Sha256;
}

export interface ValidationRequest {
  staging_id: Sha256;
  retry_failed?: boolean;
}

export interface ApiErrorDetail {
  code: string;
  message: string;
  head_version_id?: Sha256;
  [key: string]: unknown;
}
