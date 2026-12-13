import type { DataProvenance } from "./provenance";

export type CaseStatus =
  "created" | "mesh_uploaded" | "mesh_validated" | "mesh_rejected" | "plan_generated";

export interface MeshAsset {
  arch: "upper" | "lower";
  file_path: string;
  original_filename: string;
  uploaded_at: string;
}

export interface PreparationJob {
  job_id: string;
  case_id?: string;
  arch?: string;
  source_artifact_hash?: string;
  operation?: string;
  parameters?: Record<string, unknown>;
  mode?: string;
  state?: "queued" | "running" | "completed" | "failed" | "cancelled";
  queued_at?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  duration_ms?: number | null;
  progress?: number | null;
  progress_stage?: string | null;
  output_artifact_hash?: string | null;
  error?: { code?: string; message?: string } | null;
  cache_hit?: boolean;
  reused?: boolean;
  duplicate?: boolean;
  result?: Record<string, unknown> | null;
  clinical_axes?: boolean;
}

export interface PreparationOperation {
  operation?: string;
  algorithm?: string;
  truth_state?: string;
  clinical_axes?: boolean;
}

export interface PreparationQualitySide {
  vertex_count?: number;
  face_count?: number;
  warnings?: string[];
  blockers?: string[];
}

export interface PreparationState {
  readiness?: string;
  version?: number;
  operations?: PreparationOperation[];
  quality_comparison?: {
    source?: PreparationQualitySide;
    prepared?: PreparationQualitySide;
  } | null;
  active?: {
    output_sha256?: string;
    source_sha256?: string;
    role?: string;
    truth_state?: string;
    geometry_class?: string;
    job_id?: string | null;
    observed_anatomy?: boolean;
    replaces_source?: boolean;
  } | null;
  source_sha256?: string;
  fdi_assigned?: boolean;
  occlusion_established?: boolean;
  clinical_axes?: boolean;
  clinically_segmented?: boolean;
  clinically_ready?: boolean;
  future_segmentation_input?: {
    uses_derived_hash_as_source?: boolean;
    uses_prepared_mesh?: boolean;
    source_sha256?: string | null;
    prepared_sha256?: string | null;
    clinically_ready?: boolean;
  };
  versions?: Array<{
    operation?: string;
    algorithm?: string;
    library_version?: string;
    job_id?: string | null;
    source_sha256?: string;
    output_sha256?: string | null;
    truth_state?: string;
    geometry_class?: string;
  }>;
  components?: Array<{ id: number; face_count: number; vertex_count?: number }>;
}

export interface SegmentationJob {
  job_id: string;
  case_id?: string;
  arch?: string;
  prepared_input_sha?: string;
  source_sha256?: string;
  backend?: string;
  model_sha256?: string | null;
  state?: "queued" | "running" | "completed" | "failed" | "cancelled";
  queued_at?: string | null;
  started_at?: string | null;
  ended_at?: string | null;
  duration_ms?: number | null;
  progress?: number | null;
  progress_stage?: string | null;
  output_run_id?: string | null;
  error?: { code?: string; message?: string; availability?: string } | null;
  blocked?: boolean;
  real_inference?: boolean;
  duplicate?: boolean;
  semantic_identity?: string;
  fdi_assigned?: boolean;
  clinically_segmented?: boolean;
  clinical_accuracy_claim?: boolean;
  self_test_state?: string | null;
  quality_evaluation?: string | null;
  validation_status?: string | null;
  instance_count?: number | null;
  segmentation_summary?: SegmentationModelSummary | null;
  gingiva_segmentation?: GingivaSegmentationResult | null;
  source_face_mapping?: {
    status?: string;
    method?: string;
    face_count?: number;
    source_mesh_sha256?: string;
    prepared_mesh_sha256?: string;
  } | null;
  evidence_bundle_sha256?: string | null;
  execution_origin?: string | null;
  review_state?: string | null;
  requires_review?: boolean;
  clinically_verified?: boolean;
  split_available?: boolean;
}

export interface GingivaSegmentationResult {
  schema: string;
  arch: "upper" | "lower";
  status: string;
  label: 0;
  label_source: string;
  mask_rule: string;
  source_mesh_sha256: string;
  source_face_count: number;
  mapped_face_count: number;
  source_corner_count: number;
  source_face_indices: number[];
  source_face_mapping: {
    status: string;
    method: string;
    corner_mapping: string;
    source_corner_count: number;
    topology_modified: false;
  };
  provenance: "real" | "generated" | "experimental" | "fixture" | "clinically_reviewed";
  fixture: false;
  requires_review: true;
  clinically_reviewed: false;
  quality: {
    gingiva_face_count: number;
    gingiva_coverage_fraction: number;
    gingiva_connected_component_count: number;
    gingiva_component_face_counts: number[];
    tooth_face_count: number;
    uncertain_face_count: number;
    unassigned_face_count: number;
    unmapped_face_count: number;
    conflicting_label_face_count: number;
    tooth_gingiva_boundary_edge_count: number;
    tooth_gingiva_boundary_component_count: number;
    tooth_gingiva_boundary_endpoint_count: number;
    tooth_gingiva_boundary_branch_vertex_count: number;
    gingiva_enclosed_by_single_tooth_candidate_count: number;
    manifold_source_edge_count: number;
    open_source_edge_count: number;
    open_gingiva_edge_count: number;
    nonmanifold_source_edge_count: number;
    nonmanifold_gingiva_edge_count: number;
    source_face_mapping_exact: true;
    source_corner_mapping_exact: true;
    source_topology_preserved: true;
    geometry_evidence: string;
    clinical_accuracy_claim: false;
  };
  labels_artifact?: {
    path?: string;
    sha256?: string;
    schema?: string;
    source_face_id_array?: string;
    face_instance_array?: string;
    face_semantic_array?: string;
  };
}

export interface SegmentationModelSummary {
  model_name?: string;
  source_face_count?: number;
  mapped_face_count?: number;
  tooth_face_count?: number;
  gingiva_face_count?: number;
  uncertain_face_count?: number;
  unassigned_face_count?: number;
  tooth_instance_count?: number;
  semantic_labels_are_fdi?: boolean;
  prediction_is_machine_output_requires_review?: boolean;
}

export interface SegmentationInstance {
  instance_id: string;
  raw_model_class?: number | null;
  model_class_label?: string;
  model_class_mapping?: string;
  truth_state?: string;
  review_state?: string;
  verification_state?: string;
  visible?: boolean;
  fdi?: number | null;
  real_inference?: boolean;
  confidence?: number | null;
  confidence_available?: boolean;
  missing_explicit?: boolean;
  doctor_authored_identity?: {
    label?: string | null;
    fdi?: number | null;
    actor_role?: string;
    comment?: string;
    clinical_verification?: boolean;
    inferred?: boolean;
    truth_state?: string;
  } | null;
  findings?: Array<{ comment?: string; actor_role?: string; clinical_verification?: boolean }>;
}

export interface SegmentationState {
  availability?: string | null;
  capability_state?: string | null;
  semantic_identity?: string;
  fdi_assigned?: boolean;
  clinically_segmented?: boolean;
  clinical_accuracy_claim?: boolean;
  self_test_state?: string | null;
  quality_evaluation?: string | null;
  split_available?: boolean;
  active_run?: {
    run_id?: string;
    status?: string;
    reviewable?: boolean;
    real_inference?: boolean;
    prepared_sha256?: string;
    source_sha256?: string;
    inference_kind?: string;
    semantic_identity?: string;
    execution_origin?: string | null;
    native_execution?: boolean;
    validation_status?: string | null;
    instance_count?: number | null;
    segmentation_summary?: SegmentationModelSummary | null;
    gingiva_segmentation?: GingivaSegmentationResult | null;
    source_face_mapping?: SegmentationJob["source_face_mapping"];
    evidence_bundle_sha256?: string | null;
    requires_review?: boolean;
    clinically_verified?: boolean;
    quality_evaluation?: string | null;
    blocker?: { code?: string; message?: string; availability?: string } | null;
  } | null;
  review?: {
    run_id?: string;
    reviewable?: boolean;
    reason?: string;
    selected_instance_id?: string | null;
    focused_instance_id?: string | null;
    instances?: SegmentationInstance[];
    model_snapshot_hash?: string | null;
    boundary_correction?: {
      status?: string;
      reason?: string;
      technical_blocker?: string;
      boundary_edit?: string;
      brush?: string;
    } | null;
    downstream_freshness?: Record<
      string,
      { status?: string; reason?: string | null; clinical_verification?: boolean }
    >;
    verification?: {
      role?: string;
      clinical_verification?: boolean;
      rows?: Array<{
        instance_id?: string;
        verification_state?: string;
        review_state?: string;
        geometry_status?: string;
        missing_explicit?: boolean;
        model_class?: number | null;
        identity?: {
          display?: string;
          doctor_authored_label?: string | null;
          doctor_authored_truth?: string;
          verification_state?: string;
          missing_status?: string;
        };
      }>;
    } | null;
    deterministic_validation?: {
      surface_geometry?: string;
      clinically_ready?: boolean;
      clinical_accuracy?: string;
      findings?: Array<{ name?: string; state?: string; detail?: string }>;
    } | null;
    anatomy?: ToothAnatomyReport | null;
  } | null;
}

export interface ToothAnatomyAxis {
  kind?: string;
  state?: string;
  truth_state?: string;
  method?: string;
  value?: number[] | null;
  previous?: number[] | null;
  actor_role?: string;
  comment?: string;
  timestamp?: string;
  parent_version?: number;
  source_geometry_hash?: string;
  clinically_verified?: boolean;
  final?: boolean;
  clinical?: boolean;
  requires_review?: boolean;
}

export interface ToothAnatomyReport {
  contract_version?: string;
  reviewed_result_id?: string;
  source_sha256?: string;
  prepared_sha256?: string;
  parent_snapshot_hash?: string;
  parent_version?: number;
  timestamp?: string;
  clinically_verified?: boolean;
  fdi_inferred?: boolean;
  arch?: {
    arch?: string | null;
    truth?: string;
    clinical_midline?: { state?: string; truth_state?: string };
    geometric_centerline?: {
      state?: string;
      truth_state?: string;
      clinical_midline?: boolean;
      reason?: string;
    };
  };
  teeth?: ToothAnatomyTooth[];
  relationships?: {
    state?: string;
    truth_state?: string;
    kind?: string;
    clinical?: boolean;
    fdi_inferred?: boolean;
  };
  space?: {
    state?: string;
    truth_state?: string;
    clinical_crowding?: boolean;
    clinical_spacing?: boolean;
    clinical_diagnosis?: boolean;
  };
}

export interface ToothAnatomyTooth {
  instance_id?: string;
  doctor_authored_identity?: { label?: string | null; truth_state?: string } | null;
  geometry_availability?: string;
  surface_availability?: string;
  truth_state?: string;
  review_state?: string;
  validation_state?: string;
  clinically_verified?: boolean;
  fdi_inferred?: boolean;
  descriptors?: {
    centroid?: number[];
    dimensions?: number[];
    long_axis?: number[];
    clinical_interpretation?: boolean;
  } | null;
  axis?: ToothAnatomyAxis;
  root_axis?: { state?: string; kind?: string };
  landmarks?: Record<string, { state?: string; truth_state?: string }>;
}

export interface MeshQualityRow {
  name: string;
  label: string;
  state: string;
  detail: string;
  clinically_ready?: boolean;
}

export interface MeshQualityReport {
  role?: string;
  truth_state?: string;
  clinically_ready?: boolean;
  rows?: MeshQualityRow[];
}

export interface IntakeArtifact {
  format?: string;
  readiness?: string;
  sha256?: string;
  truth_state?: string;
  clinically_ready?: boolean;
  lifecycle?: string;
  vertex_count?: number;
  face_count?: number;
  warnings?: string[];
  blockers?: string[];
  occlusion_established?: boolean;
  fdi_assigned?: boolean;
  arch?: { arch?: string; truth?: string; filename_used?: boolean };
  bounding_box?: { min: number[]; max: number[] } | null;
  quality_report?: MeshQualityReport | null;
  replaced_source_sha256?: string | null;
  segmentation_input?: {
    source_sha256?: string;
    prepared_sha256?: string | null;
    uses_prepared_mesh?: boolean;
    uses_derived_hash_as_source?: boolean;
    clinically_ready?: boolean;
    input_role?: string;
  };
  preparation?: PreparationState | null;
  segmentation?: SegmentationState | null;
}

export interface DoctorPrescription {
  treatment_goals: string;
  movement_preferences: string;
  staging_preferences: string;
  ipr_preferences: string;
  attachment_preferences: string;
  notes: string;
  constraints: string[];
  locks: string[];
  exclusions: string[];
}

export interface DoctorReviewAction {
  id: string;
  action: string;
  actor_role: "doctor" | "technician" | "reviewer" | string;
  timestamp: string;
  target: string;
  comment: string;
  clinical_verification: boolean;
  rewrites_model: boolean;
  model_snapshot_hash?: string | null;
}

export interface DoctorAuditEvent {
  id: string;
  actor_role: string;
  timestamp: string;
  previous_state: string | null;
  new_state: string | null;
  previous_hash: string | null;
  resulting_hash: string | null;
  kind: string;
  detail: string;
}

/** Server projection. The client does not derive a second lifecycle. */
export interface DoctorFoundation {
  doctor_lifecycle: string;
  lifecycle_label: string;
  technical_intake_status: string;
  view_mode: "doctor_cad" | "patient_presentation";
  prescription: DoctorPrescription;
  review_actions: DoctorReviewAction[];
  audit: DoctorAuditEvent[];
  hierarchy: {
    primary_state: string;
    primary_explanation: string;
    primary_action: { id: string; label: string } | null;
  };
  state_hash: string;
  clinical_verification: false;
}

export interface Case {
  id: string;
  patient_reference: string;
  status: CaseStatus;
  meshes: MeshAsset[];
  created_at: string;
  intake_artifacts?: IntakeArtifact[];
  superseded_intake_artifacts?: IntakeArtifact[];
  intake_summary?: {
    upper_present?: boolean;
    lower_present?: boolean;
    occlusion_established?: boolean;
    requires_both_arches?: boolean;
  };
  foundation?: DoctorFoundation;
  treatment_setups?: Record<string, TreatmentSetupDocument>;
  staging_documents?: Record<string, StagingDocument>;
  occlusion_document?: OcclusionDocument | null;
  validation_document?: ValidationDocument | null;
  refinement_document?: RefinementDocument | null;
  manufacturing_document?: ManufacturingDocument | null;
  final_review_document?: FinalReviewDocument | null;
}

export interface FinalReviewSection {
  domain?: string;
  state?: string;
  source_state?: string;
  detail?: string;
  blocks?: boolean;
}

export interface FinalReviewFinding {
  finding_id?: string;
  rule_id?: string;
  domain?: string;
  state?: string;
  title?: string;
  blocks?: boolean;
  acknowledgement?: { state?: string; changes_computed_state?: boolean } | null;
}

export interface FinalReviewRecord {
  review_id?: string;
  version?: number;
  final_state?: string;
  doctor_decision?: string | null;
  summary?: string;
  clinical_approval?: boolean;
  clinically_verified?: boolean;
  clinically_safe?: boolean | null;
  manufacturable?: boolean;
  printable?: boolean;
  claims_clinical_readiness?: boolean;
  sections?: FinalReviewSection[];
  findings?: FinalReviewFinding[];
  version_binding?: {
    reviewed_version?: number | null;
    setup_version?: number | string | null;
    staging_version?: number | string | null;
    validation_version?: number | string | null;
    manufacturing_prep_version?: number | string | null;
    setup_id?: string | null;
    staging_id?: string | null;
    validation_id?: string | null;
    manufacturing_prep_id?: string | null;
  };
  provenance?: {
    method?: string;
    method_version?: string;
    author_role?: string;
    timestamp?: string;
    action?: string;
    affected_domain?: string | null;
    affected_instance?: string | null;
    affected_stage_index?: number | null;
    comment?: string | null;
    version_binding?: FinalReviewRecord["version_binding"];
  };
  actions?: Array<{
    action_id?: string;
    kind?: string;
    author_role?: string;
    timestamp?: string;
    comment?: string | null;
    affected_domain?: string | null;
    clinical_approval?: boolean;
    version_binding?: FinalReviewRecord["version_binding"];
  }>;
  reopen?: {
    verification_state?: string | null;
    package_state?: string | null;
    changes_exports?: boolean;
  };
}

export interface FinalReviewDocument {
  active_review_id?: string | null;
  clinical_approval?: boolean;
  clinically_verified?: boolean;
  claims_clinical_readiness?: boolean;
  reviews?: FinalReviewRecord[];
}

export interface ValidationFinding {
  finding_id?: string;
  domain?: string;
  severity?: string;
  state?: string;
  title?: string;
  rule_id?: string;
  remediation?: string;
  blocking?: boolean;
  affected?: { arch?: string | null; stage_index?: number; instance_id?: string };
}

export interface ValidationReport {
  validation_id?: string;
  version?: number;
  technical_state?: string;
  truth_state?: string;
  clinically_approved?: boolean;
  clinically_safe?: null;
  findings?: ValidationFinding[];
  domains?: Record<string, { state?: string; finding_count?: number }>;
  provenance?: { method?: string; method_version?: string };
  manufacturing?: { state?: string; manufacturable?: boolean };
  export_artifact?: { embeddable?: boolean; export_implemented?: boolean };
}

export interface ValidationDocument {
  active_report_id?: string | null;
  freshness?: string;
  stale_reason?: string | null;
  reports?: ValidationReport[];
  acknowledgements?: Array<{ finding_id?: string; state?: string; comment?: string; actor_role?: string }>;
  clinically_approved?: boolean;
}

export interface RefinementActionRecord {
  kind?: string;
  actor_role?: string;
  previous_state?: string | null;
  new_state?: string | null;
  comment?: string;
  parent_validation_version?: number | null;
  clinical_verification?: boolean;
}

export interface RefinementDocument {
  review_state?: string;
  clinical_approval?: boolean;
  clinically_approved?: boolean;
  actions?: RefinementActionRecord[];
  corrections?: Array<{ kind?: string; source_evidence_unchanged?: boolean }>;
  stale_dependents?: string[];
  lifecycle?: { system?: string; applied?: boolean; projected_marker?: string | null; clinical_approval?: boolean };
}

export interface ManufacturingCapability {
  state?: string;
  truth_state?: string;
  reason?: string;
  message?: string;
  value?: unknown;
  manufactured?: boolean;
  manufacturable?: boolean;
  fabricated?: boolean;
  clinically_validated_thickness?: boolean;
  output_hash?: string | null;
}

export interface ManufacturingPreparation {
  preparation_id?: string;
  version?: number;
  selected_stage?: number | null;
  readiness?: string;
  manufacturable?: boolean;
  clinically_approved?: boolean;
  truth_state?: string;
  trimline?: ManufacturingCapability;
  shell?: ManufacturingCapability;
  thickness?: ManufacturingCapability;
  undercut?: ManufacturingCapability;
  insertion_direction?: ManufacturingCapability;
  attachment_integration?: ManufacturingCapability & { baked_into_anatomy?: boolean };
  provenance?: { method?: string; method_version?: string; author_role?: string };
  findings?: Array<{ title?: string; state?: string }>;
}

export interface ManufacturingVerification {
  verification_id?: string;
  version?: number;
  artifact_id?: string | null;
  artifact_version?: number | null;
  export_id?: string;
  export_hash?: string | null;
  reopened_hash?: string | null;
  verification_state?: string;
  units?: string;
  scale?: string;
  printer_compatibility?: string;
  manufacturable?: boolean;
  printable?: boolean;
  clinically_approved?: boolean;
  findings?: Array<{ rule_id?: string; state?: string; title?: string; blocks?: boolean }>;
}

export interface ManufacturingPackage {
  package_id?: string;
  version?: number;
  package_kind?: string;
  readiness?: string;
  manifest_hash?: string;
  package_hash?: string;
  manufacturable?: boolean;
  printable?: boolean;
  clinically_approved?: boolean;
  printer_compatibility?: string;
  manifest?: {
    stages?: Array<number | null>;
    readiness?: string;
    findings?: Array<{ rule_id?: string; state?: string; title?: string; blocks?: boolean }>;
    reverification?: { verification_state?: string } | null;
  };
}

export interface ManufacturingPackageVerification {
  package_verification_id?: string;
  verification_state?: string;
  manifest_hash?: string | null;
  recomputed_hash?: string | null;
}

export interface ManufacturingDocument {
  active_preparation_id?: string | null;
  active_artifact_id?: string | null;
  active_export_id?: string | null;
  active_verification_id?: string | null;
  active_package_id?: string | null;
  active_package_verification_id?: string | null;
  freshness?: string;
  stale_reason?: string | null;
  package_freshness?: string;
  package_stale_reason?: string | null;
  manufacturable?: boolean;
  clinically_approved?: boolean;
  preparations?: ManufacturingPreparation[];
  artifacts?: ManufacturingArtifact[];
  exports?: ManufacturingExportRecord[];
  verifications?: ManufacturingVerification[];
  packages?: ManufacturingPackage[];
  package_verifications?: ManufacturingPackageVerification[];
}

export interface ManufacturingArtifact {
  artifact_id?: string;
  version?: number;
  readiness?: string;
  geometry_hash?: string | null;
  geometry_type?: string;
  manufacturable?: boolean;
  printable?: boolean;
  manufacturing_approved?: boolean;
  truth_state?: string;
  trimline?: ManufacturingCapability;
  shell?: ManufacturingCapability;
  thickness?: ManufacturingCapability & {
    minimum?: number;
    maximum?: number;
    mean?: number;
    acceptable_range?: null;
  };
  undercut?: ManufacturingCapability;
  insertion_direction?: ManufacturingCapability;
  attachment_integration?: ManufacturingCapability & { baked_into_anatomy?: boolean };
  provenance?: { method?: string; method_version?: string };
  qc?: Array<{ rule_id?: string; state?: string }>;
}

export interface ManufacturingExportRecord {
  export_id?: string;
  version?: number;
  format?: string;
  geometry_hash?: string;
  exported_sha256?: string;
  printer_compatibility?: string;
  manufacturable?: boolean;
  reopen?: { implemented?: boolean };
}

export interface OcclusionMeasureState {
  availability?: string;
  truth_state?: string;
  reason?: string;
  value?: unknown;
  clinical_interpretation?: string;
}

export interface OcclusionDocument {
  contract_version?: string;
  case_id?: string;
  record?: {
    truth_state?: string;
    validation_state?: string;
    upper_source?: { sha256?: string | null } | null;
    lower_source?: { sha256?: string | null } | null;
    registration_method?: string | null;
    author_role?: string | null;
    provenance?: { method?: string; author_role?: string } | null;
  };
  registration?: {
    availability?: string;
    reason?: string;
    review_state?: string;
    method?: string | null;
    source_hash?: string | null;
    original_bite_source?: unknown;
    transform_4x4?: number[][] | null;
  };
  contacts?: {
    availability?: string;
    reason?: string;
    freshness?: string;
    clinical_occlusal_contact?: null;
    clinical_interpretation?: string;
    items?: unknown[];
  };
  clearance?: {
    availability?: string;
    reason?: string;
    inter_arch_clearance?: number | null;
    penetration?: number | null;
    geometric_overlap?: boolean | null;
  };
  evaluation?: {
    evaluated_against?: string | null;
    stage_index?: number | null;
    reason?: string | null;
    setup_versions?: Record<string, { version?: number } | null>;
    staging_versions?: Record<string, { version?: number } | null>;
  };
  arch_relationship?: {
    class_i_ii_iii?: string;
    clinical_interpretation?: string;
    reason?: string;
    availability?: string;
  };
  review?: {
    state?: string;
    comment?: string;
    finding?: string;
    clinical_verification?: boolean;
  };
  analysis?: {
    overjet?: OcclusionMeasureState;
    overbite?: OcclusionMeasureState;
    crossbite_candidates?: OcclusionMeasureState;
    occlusal_clearance?: OcclusionMeasureState;
    bite_shift?: OcclusionMeasureState;
  };
  validation_findings?: string[];
  freshness?: string;
  stale?: boolean;
  stale_reason?: string | null;
  computed_results?: unknown[];
  clinically_approved?: boolean;
  clinical_occlusal_contact?: null;
}

export interface StagingDocument {
  active_staging_id?: string | null;
  stagings?: StagingPlan[];
}

export interface StagingPlan {
  staging_id?: string;
  status?: string;
  stage_count?: number;
  current_stage_index?: number;
  source_setup_id?: string;
  source_setup_version?: number;
  clinically_verified?: boolean;
  provenance?: { interpolation_mode?: string };
  prescription?: { movement_limit?: { availability?: string } };
  validation_findings?: string[];
  ipr_events?: unknown[];
  attachment_events?: unknown[];
  ipr_records?: ApplianceRecord[];
  attachment_records?: ApplianceRecord[];
  auxiliary_records?: ApplianceRecord[];
  attachment_library?: AttachmentDefinition[];
  appliance_validation?: string[];
  stages?: StagingStep[];
}

export interface AttachmentDefinition {
  definition_id?: string;
  name?: string;
  type?: string;
  clinical_efficacy?: string;
  manufacturing_ready?: boolean;
}

export interface ApplianceRecord {
  record_id?: string;
  status?: string;
  stage_index?: number;
  placement_stage?: number;
  removal_stage?: number;
  affected_instances?: string[];
  instance_id?: string | null;
  amount_state?: string;
  amount?: number | null;
  auxiliary_type?: string;
  availability?: string;
  stale?: boolean;
  stale_reason?: string | null;
  clinical_appropriateness?: string;
  clinical_limit?: string;
  clinical_efficacy?: string;
  derived_geometry?: { truth_state?: string; mesh_hash?: string; vertices?: unknown[] };
  provenance?: { method?: string };
}

export interface StagingStep {
  stage_index?: number;
  teeth?: Array<{
    instance_id?: string;
    placement?: { truth_state?: string };
    delta_from_previous?: { translation_magnitude?: number };
  }>;
  geometric_contact?: { geometric_collision?: boolean | string };
}

export interface TreatmentSetupDocument {
  contract_version?: string;
  case_id?: string;
  active_setup_id?: string | null;
  ranked?: boolean;
  clinically_verified?: boolean;
  setups?: TreatmentSetupRecord[];
}

export interface TreatmentSetupRecord {
  setup_id?: string;
  parent_setup_id?: string | null;
  parent_version?: number | null;
  version?: number;
  status?: string;
  label?: string;
  truth_state?: string;
  clinically_verified?: boolean;
  fdi_required?: boolean;
  author_role?: string;
  prescription?: {
    role?: string;
    fields?: Record<string, string | string[]>;
    satisfies_clinical_goals?: boolean;
  };
  arch?: {
    user_arch?: string | null;
    user_arch_truth?: string;
    geometric_centerline?: { state?: string; clinical_midline?: boolean };
    clinical_midline?: { state?: string };
    doctor_curve?: { state?: string; truth_state?: string };
    descriptors?: { state?: string; clinical_diagnosis?: boolean; clinical_midline?: boolean };
  };
  teeth?: TreatmentSetupTooth[];
  validation?: { findings?: string[]; repaired?: boolean };
  clinical_superiority?: boolean;
  constraints?: {
    translation_limits?: { availability?: string };
    root_constraints?: { availability?: string };
  };
  geometric_contact?: { geometric_collision?: boolean | string; clinical_diagnosis?: boolean };
  history?: Array<{ version?: number; operation?: string; actor_role?: string; comment?: string }>;
}

export interface TreatmentSetupTooth {
  instance_id?: string;
  identity_label?: string | null;
  fdi?: number | null;
  surface_availability?: string;
  placement?: {
    truth_state?: string;
    translation?: { state?: string; value?: number[] | null };
    rotation?: { state?: string; value?: number[] | null };
  };
}

export interface MeshValidationResult {
  is_valid: boolean;
  triangle_count: number;
  is_watertight: boolean;
  errors: string[];
}

export interface ToothPosition {
  fdi_number: number;
}

export interface Stage {
  index: number;
  tooth_positions: ToothPosition[];
  provenance: DataProvenance;
  fixture: boolean;
  notes: string;
}

export interface TreatmentPlan {
  id: string;
  case_id: string;
  stages: Stage[];
  provenance: DataProvenance;
  fixture: boolean;
  notes: string;
  created_at: string;
}
