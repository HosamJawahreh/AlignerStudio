/**
 * In-memory Screen 3 session for the imported Keep-All demo.
 *
 * The crown bytes come from the read-only demo endpoint. Poses, stages and history
 * live in this object only. No method calls the treatment API or an acceptance route.
 */

import { Screen3ApiError, decodeArchContext, type Screen3Api } from "../api";
import {
  canonicalQuaternion,
  composeIncrement,
  frameIncrementToWorld,
  lerp,
  slerp,
  type Mat3,
  type Quat,
  type Vec3,
} from "../rigidPose";
import type {
  Arch,
  BatchEditRequest,
  ConventionConfig,
  EditResult,
  FramesDocument,
  GeometryManifest,
  HistoryDocument,
  IncrementEditRequest,
  PlanDocument,
  PoseVector,
  QuatWire,
  SessionSummary,
  StagingDocument,
  StagingRegenerateResult,
  StagingSummary,
  ToothFrameDocument,
  ToothRef,
  ToothView,
  ValidationDocument,
  Vec3Wire,
  VersionView,
} from "../types";

/** Research preview spacing. Not a clinical stage limit. */
export const DEMO_STAGE_TRANSLATION_MM = 0.25;
export const DEMO_STAGE_ROTATION_RAD = (2 * Math.PI) / 180;
export const DEMO_POSE_EPSILON_MM = 1e-4;
export const DEMO_POSE_EPSILON_RAD = 1e-4;

const IDENTITY_FRAME: Mat3 = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

const CONVENTION: ConventionConfig = {
  config_id: "a".repeat(64),
  rotation_sign: 1,
  rotation_sign_status: "DEMO_VISUAL",
  l0_delta_semantics_status: "DEMO_VISUAL",
  stage_limit_translation_mm: 0,
  stage_limit_rotation_deg: 0,
  stage_limit_vertex_mm: null,
  stage_limits_clinical_limit: false,
  timing_mode: "demo_linear",
  timing_status: "NOT_CLINICAL",
  source: "demo_workspace",
  schema: "demo-convention/1",
  clinical_dof_convention: "not_assigned",
};

export interface DemoToothRecord {
  tooth_ref: ToothRef;
  arch: Arch;
  accepted_fdi: null;
  crown_binding_sha256: string;
  pivot_mm: Vec3Wire;
  demo_label: string;
  demo_chart_index: number;
}

export interface DemoWorkspaceDocument {
  schema: "alignerstudio.demo_workspace/1";
  presentation?: "keep_all_preview" | "original_scan";
  segmentation_available?: boolean;
  doctor_message?: string;
  source_kind?: string;
  segmentation_status?: {
    state: "blocked" | "not_run";
    backend: string | null;
    runtime_reason: string | null;
    message: string;
    technical_blocker?: string | null;
    inference_ran: false;
    manual_test_available: false;
  };
  source_scan_sha256?: { upper: string; lower: string };
  face_count?: { upper: number | null; lower: number | null };
  case_id: string;
  session_id: string;
  clinical_acceptance: false;
  treatment_session_created: false;
  fdi_authoritative: false;
  writes: false;
  blob_sha256: string;
  blob_byte_length: number;
  teeth: DemoToothRecord[];
  crowns: GeometryManifest["crowns"];
  contacts?: { a: string; b: string; separation_mm: number }[];
}

interface LiveTooth extends DemoToothRecord {
  rotation: Quat;
  translation: Vec3;
}

interface Snapshot {
  versionId: string;
  teeth: LiveTooth[];
}

function versionId(index: number): string {
  return index.toString(16).padStart(64, "0");
}

function cloneTeeth(teeth: readonly LiveTooth[]): LiveTooth[] {
  return teeth.map((tooth) => ({
    ...tooth,
    pivot_mm: [...tooth.pivot_mm] as Vec3Wire,
    rotation: [...tooth.rotation] as Quat,
    translation: [...tooth.translation] as Vec3,
  }));
}

function movementSteps(tooth: LiveTooth): number {
  if (!hasPreviewMovement(tooth)) return 0;
  const travel = Math.hypot(tooth.translation[0], tooth.translation[1], tooth.translation[2]);
  const angle = rotationAngle(tooth.rotation);
  return Math.max(
    1,
    Math.ceil(travel / DEMO_STAGE_TRANSLATION_MM),
    Math.ceil(angle / DEMO_STAGE_ROTATION_RAD),
  );
}

function stageCountFor(teeth: readonly LiveTooth[]): number {
  const steps = teeth.map(movementSteps);
  return steps.some((step) => step > 0) ? 1 + Math.max(...steps) : 1;
}

function toothView(tooth: LiveTooth, stageCount: number): ToothView {
  const moving = hasPreviewMovement(tooth);
  return {
    tooth_ref: tooth.tooth_ref,
    arch: tooth.arch,
    accepted_fdi: null,
    demo_label: tooth.demo_label,
    demo_chart_index: tooth.demo_chart_index,
    role: "ACTIVE",
    role_source: "demo_not_clinical",
    pose_editable: true,
    frame_id: tooth.crown_binding_sha256,
    frame_status: "ESTABLISHED",
    requires_review: false,
    crown_binding_sha256: tooth.crown_binding_sha256,
    pose: {
      pivot_mm: [...tooth.pivot_mm],
      rotation_wxyz: [...tooth.rotation],
      translation_mm: [...tooth.translation],
      convention: "tooth-pose/1",
    },
    dofs: null,
    dofs_state: "NOT_AVAILABLE",
    dofs_are_derived: true,
    out_of_range: null,
    authored: null,
    timing_window: moving ? [0, stageCount - 1] : [0, 0],
  };
}

function applyIncrement(tooth: LiveTooth, rotation: QuatWire, translation: Vec3Wire): void {
  const [worldRotation, worldTranslation] = frameIncrementToWorld(
    IDENTITY_FRAME,
    rotation,
    translation,
  );
  const [nextRotation, nextTranslation] = composeIncrement(
    tooth.rotation,
    tooth.translation,
    worldRotation,
    worldTranslation,
  );
  tooth.rotation = canonicalQuaternion(nextRotation);
  tooth.translation = nextTranslation;
}

function rotationAngle(rotation: Quat): number {
  const w = Math.min(1, Math.abs(rotation[0]));
  return 2 * Math.acos(w);
}

function hasPreviewMovement(tooth: LiveTooth): boolean {
  const travel = Math.hypot(tooth.translation[0], tooth.translation[1], tooth.translation[2]);
  return travel > DEMO_POSE_EPSILON_MM || rotationAngle(tooth.rotation) > DEMO_POSE_EPSILON_RAD;
}

function poseVector(tooth: LiveTooth, factor: number): PoseVector {
  const rotation = slerp([1, 0, 0, 0], tooth.rotation, factor);
  const translation = lerp([0, 0, 0], tooth.translation, factor);
  return [...rotation, ...translation];
}

export function createDemoScreen3Api(
  document: DemoWorkspaceDocument,
  options: {
    blob: ArrayBuffer;
    context?: (arch: Arch) => Promise<{
      buffer: ArrayBuffer;
      baseFaceStart?: number;
      shellStatus?: string;
      shellSource?: string;
    } | null>;
  },
): Screen3Api {
  if (document.clinical_acceptance !== false || document.treatment_session_created !== false) {
    throw new Error("demo_document_invalid");
  }
  if (document.fdi_authoritative !== false || document.writes !== false) {
    throw new Error("demo_document_invalid");
  }
  const initial: LiveTooth[] = document.teeth.map((tooth) => ({
    ...tooth,
    accepted_fdi: null,
    rotation: [1, 0, 0, 0],
    translation: [0, 0, 0],
  }));
  const history: Snapshot[] = [{ versionId: versionId(1), teeth: cloneTeeth(initial) }];
  let head = 0;
  const refused = (code: string) =>
    new Screen3ApiError(409, { code, message: code, clinical_acceptance: false });

  const current = () => history[head];

  const versionView = (snap: Snapshot, index: number): VersionView => ({
    version_id: snap.versionId,
    parent_version_id: index === 0 ? null : history[index - 1].versionId,
    created_at: "1970-01-01T00:00:00Z",
    author: { kind: "system", actor_id: null, engine: "demo_workspace" },
    operation: index === 0 ? "demo_stage0" : "demo_preview",
    description: "Visual preview. Not a clinical prescription.",
    pose_set_hash: snap.versionId,
    convention_config_id: CONVENTION.config_id,
    is_head: index === head,
    truth_label: "PROPOSED",
  });

  const stagingDocument = (): StagingDocument => {
    const snap = current();
    const order = snap.teeth.map((tooth) => tooth.tooth_ref);
    const steps = snap.teeth.map(movementSteps);
    const count = stageCountFor(snap.teeth);
    const stages = Array.from({ length: count }, (_, index) => {
      const factors = steps.map((step) => (step === 0 ? 0 : Math.min(1, index / step)));
      return {
        stage_id: `${snap.versionId}:${index}`,
        index,
        parent_stage_id: index === 0 ? null : `${snap.versionId}:${index - 1}`,
        factors,
        poses: snap.teeth.map((tooth, slot) => poseVector(tooth, factors[slot])),
      };
    });
    return {
      case_id: document.case_id,
      session_id: document.session_id,
      session_status: "ACTIVE",
      head_version_id: snap.versionId,
      is_head_version: true,
      coordinate_space: "S",
      units: "mm",
      pose_encoding: ["w", "x", "y", "z", "tx", "ty", "tz"],
      geometry_included: false,
      convention_config: CONVENTION,
      staging_id: snap.versionId,
      version_id: snap.versionId,
      pose_set_hash: snap.versionId,
      convention_config_id: CONVENTION.config_id,
      algorithm: "demo_linear_visual/1",
      stage_count: count,
      first_stage_id: stages[0].stage_id,
      last_stage_id: stages[stages.length - 1].stage_id,
      tooth_order: order,
      excluded: [],
      required_stages: Object.fromEntries(order.map((ref, slot) => [ref, steps[slot]])),
      limits: { clinical_limit: false },
      timing: { status: "NOT_CLINICAL" },
      truth_label: "PROPOSED",
      clinically_verified: false,
      roles: snap.teeth.map(() => "ACTIVE" as const),
      pivots_mm: snap.teeth.map((tooth) => [...tooth.pivot_mm] as Vec3Wire),
      stages,
    };
  };

  const stagingSummary = (staging: StagingDocument): StagingSummary => ({
    state: "CURRENT",
    staging_id: staging.staging_id,
    version_id: staging.version_id,
    session_id: document.session_id,
    pose_set_hash: staging.pose_set_hash,
    convention_config_id: CONVENTION.config_id,
    algorithm: staging.algorithm,
    stage_count: staging.stage_count,
    first_stage_id: staging.first_stage_id,
    last_stage_id: staging.last_stage_id,
    tooth_order: staging.tooth_order,
    excluded: [],
    required_stages: staging.required_stages,
    limits: staging.limits,
    timing: staging.timing,
    truth_label: "PROPOSED",
    clinically_verified: false,
  });

  const planDocument = (): PlanDocument => {
    const snap = current();
    const view = versionView(snap, head);
    return {
      ...view,
      case_id: document.case_id,
      session_id: document.session_id,
      session_status: "ACTIVE",
      acceptance_kind: "demo_not_accepted",
      head_version_id: snap.versionId,
      payload: { demo: true, clinical_acceptance: false },
      convention_config: CONVENTION,
      dofs_are_derived: true,
      clinically_verified: false,
      clinical_validation: "NOT_ESTABLISHED",
      teeth: snap.teeth.map((tooth) => toothView(tooth, stageCountFor(snap.teeth))),
    };
  };

  const framesDocument = (): FramesDocument => {
    const snap = current();
    const toothFrames: Record<ToothRef, ToothFrameDocument> = {};
    for (const tooth of snap.teeth) {
      toothFrames[tooth.tooth_ref] = {
        frame_id: tooth.crown_binding_sha256,
        tooth_ref: tooth.tooth_ref,
        arch_frame_id: document.session_id,
        level: "demo_visual",
        origin_mm: [...tooth.pivot_mm],
        axes: [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
        mesial_sign: 1,
        quadrant: 0,
        status: "ESTABLISHED",
        gates: [],
        crown_binding_sha256: tooth.crown_binding_sha256,
        method: "demo_visual_frame/1",
      };
    }
    return {
      case_id: document.case_id,
      session_id: document.session_id,
      session_status: "ACTIVE",
      coordinate_space: "S",
      units: "mm",
      arch_frames: {
        upper: { arch_frame_id: document.session_id, arch: "upper" },
        lower: { arch_frame_id: document.session_id, arch: "lower" },
      },
      tooth_frames: toothFrames,
      excluded_context: [],
      teeth_requiring_review: [],
      truth_label: "PROPOSED",
      clinically_verified: false,
      clinical_validation: "NOT_ESTABLISHED",
    };
  };

  const sessionSummary = (): SessionSummary => {
    const snap = current();
    const staging = stagingDocument();
    return {
      api_version: "demo-workspace/1",
      case_id: document.case_id,
      state: "LOADED",
      status: "ACTIVE",
      status_reasons: ["demo_not_clinically_accepted"],
      legacy_session_present: false,
      session_id: document.session_id,
      head_version_id: snap.versionId,
      mutations_allowed: true,
      format_version: 2,
      acceptance_kind: "demo_not_accepted",
      source: { kind: "imported_keep_all_demo" },
      head_version: versionView(snap, head),
      version_count: head + 1,
      undo_available: head > 0,
      redo_available: head < history.length - 1,
      conventions: { current: CONVENTION, known_config_ids: [CONVENTION.config_id] },
      crown_count: snap.teeth.length,
      teeth_requiring_review: [],
      staging_state: stagingSummary(staging),
      validation_state: {
        state: "NONE",
        staging_id: null,
        clinical_limit: false,
      },
      clinically_verified: false,
      clinical_validation: "NOT_ESTABLISHED",
    };
  };

  const historyDocument = (): HistoryDocument => ({
    case_id: document.case_id,
    session_id: document.session_id,
    session_status: "ACTIVE",
    head_version_id: current().versionId,
    undo_available: head > 0,
    redo_available: head < history.length - 1,
    source_review_sha256: null,
    versions: history.slice(0, head + 1).map(versionView),
  });

  const commit = (teeth: LiveTooth[], changed: ToothView[]): EditResult => {
    history.splice(head + 1);
    const snap = { versionId: versionId(history.length + 1), teeth: cloneTeeth(teeth) };
    history.push(snap);
    head = history.length - 1;
    const staging = stagingDocument();
    return {
      case_id: document.case_id,
      session_id: document.session_id,
      session_status: "ACTIVE",
      head_version_id: snap.versionId,
      idempotent: false,
      version: versionView(snap, head),
      changed_teeth: changed,
      undo_available: true,
      redo_available: false,
      convention_config: CONVENTION,
      staging: stagingSummary(staging),
      validation_state: { state: "NONE", staging_id: null, clinical_limit: false },
      clinically_verified: false,
      clinical_validation: "NOT_ESTABLISHED",
    };
  };

  const requireBase = (base: string) => {
    if (base !== current().versionId) throw refused("version_conflict");
  };

  const manifest = (): GeometryManifest => ({
    schema: "screen3-geometry-manifest/1",
    case_id: document.case_id,
    session_id: document.session_id,
    session_status: "ACTIVE",
    coordinate_space: "S",
    units: "mm",
    byte_order: "little",
    vertex_dtype: "float32",
    face_dtype: "uint32",
    vertex_components: 3,
    face_components: 3,
    order: "tooth_sort_key",
    crown_hash: {
      algorithm: "sha256",
      input: "'aligner-crown/1\\0' + utf8(tooth_ref) + '\\0' + segment bytes",
    },
    immutable: true,
    stage_transport: "pose_only",
    screen2_final_case_manifest_sha256: "d".repeat(64),
    blob_sha256: document.blob_sha256,
    blob_byte_length: document.blob_byte_length,
    blob_url: `/cases/${document.case_id}/demo-workspace/geometry?blob_sha256=${document.blob_sha256}`,
    crowns: document.crowns.map((crown) => ({
      ...crown,
      accepted_fdi: null,
      url: "",
    })),
  });

  const validation = (): ValidationDocument => ({
    state: "NONE",
    staging_id: current().versionId,
    clinical_limit: false,
    findings_by_stage: null,
    thresholds_mm: { proximity: 0.2, contact: 0.05, collision: 0 },
    thresholds_label: "ENGINEERING",
    scope: "demo_not_validated",
    clinically_verified: false,
  });

  return {
    caseId: document.case_id,
    prefix: `/cases/${document.case_id}/demo-workspace`,
    getSession: async () => sessionSummary(),
    createSession: async () => {
      throw refused("demo_not_clinical");
    },
    getGeometryManifest: async () => manifest(),
    getGeometryBlob: async () => options.blob.slice(0),
    getArchContext: async (arch) => {
      const loaded = options.context ? await options.context(arch) : null;
      if (!loaded) return null;
      const decoded = decodeArchContext(arch, loaded.buffer);
      if (!decoded) return null;
      if (loaded.baseFaceStart) decoded.baseFaceStart = loaded.baseFaceStart;
      if (loaded.shellStatus) decoded.shellStatus = loaded.shellStatus;
      if (loaded.shellSource) decoded.shellSource = loaded.shellSource;
      return decoded;
    },
    getFrames: async () => framesDocument(),
    getPlan: async () => planDocument(),
    getToothPose: async (toothRef) => {
      const tooth = planDocument().teeth.find((item) => item.tooth_ref === toothRef);
      if (!tooth) throw refused("tooth_not_in_version");
      return {
        case_id: document.case_id,
        session_id: document.session_id,
        session_status: "ACTIVE",
        head_version_id: current().versionId,
        version_id: current().versionId,
        convention_config: CONVENTION,
        tooth,
        clinically_verified: false,
      };
    },
    numericEdit: async () => {
      throw refused("demo_dofs_not_clinical");
    },
    incrementEdit: async (body: IncrementEditRequest) => {
      requireBase(body.base_version_id);
      const teeth = cloneTeeth(current().teeth);
      const tooth = teeth.find((item) => item.tooth_ref === body.tooth_ref);
      if (!tooth) throw refused("tooth_not_in_version");
      applyIncrement(tooth, body.rotation_wxyz, body.translation_mm);
      return commit(teeth, [toothView(tooth, stageCountFor(teeth))]);
    },
    roleEdit: async () => {
      throw refused("demo_role_not_clinical");
    },
    timingWindowsEdit: async () => {
      throw refused("demo_timing_not_clinical");
    },
    stagingLimitsEdit: async () => {
      throw refused("demo_not_clinical");
    },
    toothStatusEdit: async () => {
      throw refused("demo_not_clinical");
    },
    confirmAbsentTooth: async () => {
      throw refused("demo_not_clinical");
    },
    batchEdit: async (body: BatchEditRequest) => {
      requireBase(body.base_version_id);
      const teeth = cloneTeeth(current().teeth);
      const changed: ToothView[] = [];
      for (const item of body.items) {
        if (item.kind === "numeric" || item.kind === "role") throw refused("demo_not_clinical");
        if (item.kind === "reset") {
          const refs =
            item.tooth_refs === "ALL" ? teeth.map((tooth) => tooth.tooth_ref) : item.tooth_refs;
          for (const ref of refs) {
            const tooth = teeth.find((entry) => entry.tooth_ref === ref);
            if (!tooth) throw refused("tooth_not_in_version");
            tooth.rotation = [1, 0, 0, 0];
            tooth.translation = [0, 0, 0];
            changed.push(toothView(tooth, stageCountFor(teeth)));
          }
          continue;
        }
        const tooth = teeth.find((entry) => entry.tooth_ref === item.tooth_ref);
        if (!tooth) throw refused("tooth_not_in_version");
        applyIncrement(tooth, item.rotation_wxyz, item.translation_mm);
        changed.push(toothView(tooth, stageCountFor(teeth)));
      }
      return commit(teeth, changed);
    },
    reset: async (body) => {
      requireBase(body.base_version_id);
      const teeth = cloneTeeth(current().teeth);
      const refs =
        body.tooth_refs === "ALL" ? teeth.map((tooth) => tooth.tooth_ref) : body.tooth_refs;
      const changed: ToothView[] = [];
      for (const ref of refs) {
        const tooth = teeth.find((entry) => entry.tooth_ref === ref);
        if (!tooth) throw refused("tooth_not_in_version");
        tooth.rotation = [1, 0, 0, 0];
        tooth.translation = [0, 0, 0];
        changed.push(toothView(tooth, stageCountFor(teeth)));
      }
      return commit(teeth, changed);
    },
    regenerateStaging: async () => {
      const staging = stagingDocument();
      const result: StagingRegenerateResult = {
        case_id: document.case_id,
        session_id: document.session_id,
        head_version_id: current().versionId,
        regenerated: false,
        summary_updated: false,
        staging: stagingSummary(staging),
        validation_state: { state: "NONE", staging_id: null, clinical_limit: false },
        clinically_verified: false,
      };
      return result;
    },
    getStaging: async () => stagingDocument(),
    getStage: async (stageId) => {
      const staging = stagingDocument();
      const stage = staging.stages.find((item) => item.stage_id === stageId);
      if (!stage) throw refused("stage_not_found");
      return {
        case_id: document.case_id,
        session_id: document.session_id,
        session_status: "ACTIVE" as const,
        head_version_id: staging.head_version_id,
        staging_id: staging.staging_id,
        version_id: staging.version_id,
        is_head_version: true,
        stage_count: staging.stage_count,
        stage_id: stage.stage_id,
        index: stage.index,
        parent_stage_id: stage.parent_stage_id,
        tooth_order: staging.tooth_order,
        pivots_mm: staging.pivots_mm,
        pose_encoding: staging.pose_encoding,
        poses: stage.poses,
        factors: stage.factors,
        geometry_included: false as const,
        truth_label: "PROPOSED" as const,
        clinically_verified: false as const,
      };
    },
    getHistory: async () => historyDocument(),
    restore: async (body) => {
      requireBase(body.base_version_id);
      const index = history.findIndex((snap) => snap.versionId === body.target_version_id);
      if (index < 0) throw refused("version_not_found");
      return commit(cloneTeeth(history[index].teeth), history[index].teeth.map(toothView));
    },
    undo: async (body) => {
      requireBase(body.base_version_id);
      if (head === 0) throw refused("undo_unavailable");
      head -= 1;
      const staging = stagingDocument();
      return {
        case_id: document.case_id,
        session_id: document.session_id,
        session_status: "ACTIVE" as const,
        head_version_id: current().versionId,
        idempotent: false,
        version: versionView(current(), head),
        changed_teeth: current().teeth.map(toothView),
        undo_available: head > 0,
        redo_available: true,
        convention_config: CONVENTION,
        staging: stagingSummary(staging),
        validation_state: {
          state: "NONE" as const,
          staging_id: null,
          clinical_limit: false as const,
        },
        clinically_verified: false as const,
      };
    },
    redo: async (body) => {
      requireBase(body.base_version_id);
      if (head >= history.length - 1) throw refused("redo_unavailable");
      head += 1;
      const staging = stagingDocument();
      return {
        case_id: document.case_id,
        session_id: document.session_id,
        session_status: "ACTIVE" as const,
        head_version_id: current().versionId,
        idempotent: false,
        version: versionView(current(), head),
        changed_teeth: current().teeth.map(toothView),
        undo_available: true,
        redo_available: head < history.length - 1,
        convention_config: CONVENTION,
        staging: stagingSummary(staging),
        validation_state: {
          state: "NONE" as const,
          staging_id: null,
          clinical_limit: false as const,
        },
        clinically_verified: false as const,
      };
    },
    compare: async (a, b) => ({
      case_id: document.case_id,
      session_id: document.session_id,
      session_status: "ACTIVE" as const,
      version_a: a,
      version_b: b,
      convention_config_id: CONVENTION.config_id,
      dofs_are_derived: true as const,
      changed_teeth: [],
      teeth: [],
      clinically_verified: false as const,
    }),
    submitValidation: async () => validation(),
    getValidation: async () => validation(),
    getClinicalReport: async () => {
      throw refused("demo_report_not_clinical");
    },
    getClinicalReportHtml: async () => {
      throw refused("demo_report_not_clinical");
    },
    authorizeExport: async () => {
      throw refused("demo_export_not_clinical");
    },
    exportPackage: async () => {
      throw refused("demo_export_not_clinical");
    },
  };
}
