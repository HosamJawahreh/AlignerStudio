export type GingivaDesignMode =
  | "existing"
  | "independent_observed"
  | "designed"
  | "combined"
  | "s7_4";

export interface GingivaDesignProposalPayload {
  schema: "gingiva_design_proposal/v1" | "gingiva_design_proposal/v2";
  arch: "upper" | "lower";
  source_sha256: string;
  geometry_class: "PRESENTATION_ONLY_DESIGNED_GEOMETRY";
  clinical_geometry: false;
  requires_review: true;
  acceptance_state: string;
  vertices: [number, number, number][];
  faces: [number, number, number][];
  face_provenance: Array<{
    kind: "designed_collar" | "designed_papilla" | "designed_surface";
    tooth_ref?: string;
    between_tooth_refs?: string[];
    source_face_id: number;
    support_source_vertex_ids?: number[];
    synthetic: boolean;
  }>;
  collar_count: number;
  papilla_count: number;
  face_source_ids?: number[];
  source_vertex_ids?: number[];
  tooth_boundaries?: Array<{
    tooth_ref: string;
    source_boundary_vertex_ids: number[];
    boundary_vertex_count: number;
    boundary_perimeter_mm: number;
    ordered: boolean;
    local_frame_axes: number[][];
    local_frame_normal: number[];
    source_vertex_positions_preserved: boolean;
    boundary_sha256: string;
  }>;
  quality: {
    vertex_count: number;
    face_count: number;
    degenerate_face_count: number;
    duplicate_face_count: number;
    finite: boolean;
    valid_indices: boolean;
  };
  geometry_gates: {
    available: boolean;
    self_collision_pair_count: number | null;
    tooth_collision_pair_count: number | null;
    cervical_boundary_contact_pair_count: number | null;
    checks: string;
  };
  artifact_path: string;
  artifact_sha256: string;
  mapping_status: string;
  self_intersection_check: string;
  tooth_collision_check: string;
  surface_continuity_check: string;
}

export interface ScanBaseDesignProposalPayload {
  schema: "scan_base_design_proposal/v1";
  case_id: string;
  arch: "upper" | "lower";
  source_sha256: string;
  geometry_class: "PRESENTATION_ONLY_DERIVED_GEOMETRY";
  clinical_geometry: false;
  requires_review: true;
  acceptance_state: string;
  vertices: [number, number, number][];
  faces: [number, number, number][];
  integrity: {
    vertex_count: number;
    face_count: number;
    open_edge_count: number;
    nonmanifold_edge_count: number;
    degenerate_face_count: number;
    connected_component_count: number;
    watertight_topology: boolean;
  };
  self_collision_pair_count: number | null;
  self_collision_check: string;
  flat_floor_plane_residual_mm: number | null;
  measured_minimum_base_thickness_mm: number | null;
  minimum_base_thickness_passed: boolean;
  export_reload_integrity: boolean;
  scan_attachment: string;
  scan_integrated_ready: boolean;
  integrated_with_source_scan: boolean;
  source_face_ids: number[];
  face_provenance_kind: string[];
  source_face_mapping_method: string;
  integrated_geometry_gates: {
    source_self_collision_pair_count: number | null;
    proposal_self_collision_pair_count: number | null;
    base_to_tooth_collision_pair_count: number | null;
    base_to_gingiva_collision_pair_count: number | null;
    lineage_ambiguous_face_count: number;
    component_clearance_checks: string;
  };
  edge_profile_applied: boolean;
  unsupported_controls: string[];
  gates_all_pass: boolean;
  artifact_path: string;
  artifact_sha256: string;
}

export interface S74ArchPreviewPayload {
  schema: "s7_5_screen2_reconstruction_preview/v1";
  case_id: string;
  arch: "upper" | "lower";
  source_sha256: string;
  labels_sha256: string;
  requires_review: true;
  production_eligible: false;
  gingiva: GingivaDesignProposalPayload;
  base: {
    schema: "s7_4_study_base/v1";
    vertices: [number, number, number][];
    faces: [number, number, number][];
    integrity: ScanBaseDesignProposalPayload["integrity"];
    self_collision_pair_count: number | null;
    self_collision_check: string;
    measured_depth_mm: number;
    perimeter_length_mm: number;
    floor_flatness_p95_mm: number;
    acceptance_state: string;
    stl_path: string;
    roundtrip_valid: boolean;
  };
  assembly: Record<string, unknown>;
  artifact_path: string;
  artifact_sha256: string;
}
