/**
 * Screen 2 Rebuild Scans: per-arch state machine + Doctor presenter.
 *
 * Rebuild has one Doctor action, Run Auto Rebuild. Entering the step only reads the server state
 * (a current rebuild is reused, so refresh / revisit never recomputes). The server runs one arch
 * at a time over the current case (segmented teeth, identity, prepared base, cervical transitions,
 * gingiva, base finishing) and reports the stage it is really in. The Doctor sees only those
 * stages, in plain language, with an indeterminate track: the server reports no measurable
 * progress, so there is never a percentage. Each arch appears as soon as it is ready and passes
 * its gate, so a failed arch never hides the other one.
 */

import type { CadOperationLoaderRow, CadOperationLoaderView } from "./CadOperationLoader";

export type ReconArch = "upper" | "lower";
export const RECON_ARCHES: readonly ReconArch[] = ["upper", "lower"];

/** Server stages, in execution order. */
export type ReconStage = "boundaries" | "transitions" | "gingiva" | "base" | "validating";

export type ReconServerState =
  "none" | "preparing" | "reconstructing" | "ready" | "failed" | "stale";

export interface ReconServerProvenance {
  source_scan_sha256?: string | null;
  segmentation_artifact_sha256?: string | null;
  identity_artifact_sha256?: string | null;
  reconstruction_artifact_sha256?: string | null;
  method?: string | null;
  method_version?: string | null;
  truth_classification?: string | null;
  parent_artifact?: Record<string, unknown> | null;
  parameters?: Record<string, unknown> | null;
  validation_findings?: readonly string[] | null;
  bounded_geometry_deviation?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface ReconServerStatus {
  arch?: ReconArch;
  state: ReconServerState;
  stage?: ReconStage | null;
  failure_code?: string | null;
  failure_detail?: string | null;
  reason?: string | null;
  validation?: {
    passed?: boolean;
    checks?: Record<string, unknown>;
    findings?: readonly string[];
    geometry?: {
      self_intersection_pair_count?: number;
      topology?: {
        open_edge_count?: number;
        nonmanifold_edge_count?: number;
        connected_component_count?: number;
        watertight_topology?: boolean;
      };
      base_depth_measured_mm?: number;
      base_depth_error_mm?: number;
      tooth_source_positions_exact?: boolean;
      stl_roundtrip_valid?: boolean;
    };
  } | null;
  provenance?: ReconServerProvenance | null;
  artifacts?: {
    rebuilt_mesh_sha256?: string | null;
    patient_gingiva?: {
      state?: string | null;
      tooth_deviation_mm?: number | null;
      cervical_band_deviation_mm?: number | null;
    } | null;
  } | null;
  dependencies?: Record<string, unknown> | null;
  truth_classification?: string | null;
  pipeline_version?: string | null;
  review_status?: string | null;
}

export type ReconArchState =
  /** Step not entered for this result yet. */
  | "waiting"
  /** Reading the server state on entry (no job is requested). */
  | "checking"
  /** No current rebuild; Run Auto Rebuild is needed. */
  | "idle"
  /** Queued on the server behind the other arch, or re-reading inputs. */
  | "preparing"
  /** Server is running a rebuild stage. */
  | "reconstructing"
  /** Server result is ready; it is being checked and loaded into the viewport. */
  | "displaying"
  /** Rebuilt arch is on screen. */
  | "ready"
  | "failed";

export interface ReconArchEntry {
  state: ReconArchState;
  stage: ReconStage | null;
  failureCode: string | null;
  failureDetail?: string | null;
  validation?: ReconServerStatus["validation"];
  pipelineVersion?: string | null;
  reviewStatus?: string | null;
}

export interface AutoReconState {
  /** Segmentation + identity binding this rebuild belongs to. */
  key: string | null;
  arches: Record<ReconArch, ReconArchEntry>;
  /** Every arch was already rebuilt when the step opened (no completion flash). */
  restored: boolean;
  /** The completion headline has been shown. */
  settled: boolean;
}

export type AutoReconAction =
  | { type: "enter"; key: string }
  | { type: "run"; arches: readonly ReconArch[] }
  | { type: "status"; arch: ReconArch; status: ReconServerStatus; checking?: boolean }
  | { type: "shown"; arch: ReconArch }
  | { type: "fail"; arch: ReconArch; code: string }
  | { type: "retry"; arch: ReconArch }
  | { type: "settled" }
  | { type: "reset" };

const ENTRY_WAITING: ReconArchEntry = { state: "waiting", stage: null, failureCode: null };

export const INITIAL_AUTO_RECON_STATE: AutoReconState = {
  key: null,
  arches: { upper: ENTRY_WAITING, lower: ENTRY_WAITING },
  restored: true,
  settled: false,
};

function entryFromServer(status: ReconServerStatus, checking: boolean): ReconArchEntry {
  switch (status.state) {
    case "preparing":
      return { state: "preparing", stage: null, failureCode: null };
    case "reconstructing":
      return {
        state: "reconstructing",
        stage: status.stage ?? null,
        failureCode: null,
        validation: status.validation,
        pipelineVersion: status.pipeline_version,
        reviewStatus: status.review_status,
      };
    case "ready":
      return {
        state: "displaying",
        stage: null,
        failureCode: null,
        validation: status.validation,
        pipelineVersion: status.pipeline_version,
        reviewStatus: status.review_status,
      };
    case "failed":
      return {
        state: "failed",
        stage: null,
        failureCode: status.failure_code ?? "engine_error",
        failureDetail: status.failure_detail ?? null,
        validation: status.validation,
        pipelineVersion: status.pipeline_version,
        reviewStatus: status.review_status,
      };
    case "stale":
      // A stale result is never current: on entry it simply needs a rebuild; during a run the
      // hook re-requests it.
      return { state: checking ? "idle" : "preparing", stage: null, failureCode: null };
    case "none":
    default:
      return { state: checking ? "idle" : "preparing", stage: null, failureCode: null };
  }
}

export function autoReconReducer(state: AutoReconState, action: AutoReconAction): AutoReconState {
  switch (action.type) {
    case "enter":
      return {
        key: action.key,
        arches: {
          upper: { ...ENTRY_WAITING, state: "checking" },
          lower: { ...ENTRY_WAITING, state: "checking" },
        },
        restored: true,
        settled: false,
      };
    case "run": {
      if (!state.key || action.arches.length === 0) return state;
      const arches = { ...state.arches };
      for (const arch of action.arches) arches[arch] = { ...ENTRY_WAITING, state: "preparing" };
      return { ...state, arches, restored: false, settled: false };
    }
    case "status": {
      const current = state.arches[action.arch];
      // An arch already on screen stays on screen until a new run is requested.
      if (current.state === "ready" && action.status.state === "ready") return state;
      const next = entryFromServer(action.status, Boolean(action.checking));
      return {
        ...state,
        restored: state.restored && (action.status.state === "ready" || next.state === "idle"),
        arches: { ...state.arches, [action.arch]: next },
      };
    }
    case "shown":
      if (state.arches[action.arch].state !== "displaying") return state;
      {
        const current = state.arches[action.arch];
      return {
        ...state,
        arches: { ...state.arches, [action.arch]: { ...current, state: "ready", stage: null } },
      };
      }
    case "fail":
      return {
        ...state,
        restored: false,
        arches: {
          ...state.arches,
          [action.arch]: { state: "failed", stage: null, failureCode: action.code },
        },
      };
    case "retry":
      return {
        ...state,
        restored: false,
        settled: false,
        arches: { ...state.arches, [action.arch]: { ...ENTRY_WAITING, state: "preparing" } },
      };
    case "settled":
      return { ...state, settled: true };
    case "reset":
      return INITIAL_AUTO_RECON_STATE;
    default:
      return state;
  }
}

export type AutoReconPhase = "idle" | "checking" | "running" | "complete" | "ready" | "failed";

const IN_FLIGHT: ReadonlySet<ReconArchState> = new Set([
  "preparing",
  "reconstructing",
  "displaying",
]);

export function autoReconPhase(state: AutoReconState): AutoReconPhase {
  if (!state.key) return "idle";
  const entries = RECON_ARCHES.map((arch) => state.arches[arch]);
  if (entries.some((entry) => entry.state === "checking" || entry.state === "waiting"))
    return "checking";
  if (entries.some((entry) => IN_FLIGHT.has(entry.state))) return "running";
  if (entries.every((entry) => entry.state === "ready")) {
    return state.restored || state.settled ? "ready" : "complete";
  }
  if (entries.some((entry) => entry.state === "failed")) return "failed";
  return "idle";
}

/**
 * Automation submits rebuild once the step has read the server and at least one arch still
 * needs a run. A restored rebuild, a failure, and Manual do not submit.
 */
export function shouldAutoStartReconstruction(input: {
  mode: "manual" | "automatic";
  active: boolean;
  phase: string;
  sourceKey: string | null;
  stateKey: string | null;
  archesNeedingRun: number;
  anyFailed: boolean;
  alreadyStartedKey: string | null;
}): boolean {
  return (
    input.mode === "automatic" &&
    input.active &&
    Boolean(input.sourceKey) &&
    input.stateKey === input.sourceKey &&
    input.phase === "idle" &&
    input.archesNeedingRun > 0 &&
    !input.anyFailed &&
    input.alreadyStartedKey !== input.sourceKey
  );
}

/** Arches Run Auto Rebuild would request (nothing current and nothing in flight). */
export function archesToRun(state: AutoReconState): ReconArch[] {
  if (!state.key) return [];
  if (autoReconPhase(state) !== "idle") return [];
  return RECON_ARCHES.filter((arch) => state.arches[arch].state === "idle");
}

/**
 * Current segmentation (with identity) is ready: Automation may leave Screen 2 for the
 * planning-only Screen 3 handoff. Failures and Manual stay put.
 */
export function shouldAutoAdvanceToScreen3(input: {
  mode: "manual" | "automatic";
  doctor: boolean;
  step: string;
  segmentationKey: string | null;
  segmentationCurrent: boolean;
  segmentationPhase: string;
  alreadyAdvancedKey: string | null;
}): boolean {
  return (
    input.mode === "automatic" &&
    input.doctor &&
    input.step === "auto-segmentation" &&
    Boolean(input.segmentationKey) &&
    input.segmentationCurrent &&
    (input.segmentationPhase === "complete" || input.segmentationPhase === "ready") &&
    input.alreadyAdvancedKey !== input.segmentationKey
  );
}

/**
 * Rebuild finished for the current segmentation: in Automation, continue to Verify Teeth once
 * per result. Verify is as far as Automation goes. Nothing here accepts teeth or opens Screen 3.
 */
export function shouldAutoAdvanceToVerify(input: {
  mode: "manual" | "automatic";
  doctor: boolean;
  step: string;
  rebuildKey: string | null;
  /** Current rebuilt scans passed the existing Verify handoff gate. */
  rebuildCurrent: boolean;
  rebuildPhase: string;
  restored: boolean;
  alreadyAdvancedKey: string | null;
}): boolean {
  return (
    input.mode === "automatic" &&
    input.doctor &&
    input.step === "reconstruction" &&
    Boolean(input.rebuildKey) &&
    input.rebuildCurrent &&
    (input.rebuildPhase === "complete" || input.rebuildPhase === "ready") &&
    !input.restored &&
    input.alreadyAdvancedKey !== input.rebuildKey
  );
}

export const AUTO_RECON_COPY = {
  title: "Automatically Rebuild Scans",
  run: "Run Auto Rebuild",
  panel: "Rebuild Scans",
  stage: {
    boundaries: "Preparing tooth boundaries",
    transitions: "Refining tooth–gingiva transitions",
    gingiva: "Smoothing gingival surfaces",
    base: "Finishing scan base",
    validating: "Validating rebuilt model",
  } satisfies Record<ReconStage, string>,
  displaying: "Preparing rebuilt view",
  complete: "Rebuild Complete",
  arch: (arch: ReconArch) => (arch === "upper" ? "Upper Arch" : "Lower Arch"),
  archComplete: (arch: ReconArch) => `${arch === "upper" ? "Upper" : "Lower"} scan rebuilt.`,
  archFailed: (arch: ReconArch) =>
    `${arch === "upper" ? "Upper" : "Lower"} rebuild could not be completed.`,
  archRunning: (arch: ReconArch) => `${arch === "upper" ? "Upper" : "Lower"} rebuild in progress.`,
  archWaiting: (arch: ReconArch) => `${arch === "upper" ? "Upper" : "Lower"} scan not rebuilt yet.`,
  bothFailed: "Rebuild could not be completed.",
  bothFailedDetail: "The segmented teeth are unchanged. Try again to rebuild the scans.",
  waiting: "Run Auto Rebuild to rebuild both segmented scans.",
  automatic: "Rebuild is running automatically.",
  ready: "Scans rebuilt. Continue to Verify Teeth.",
  retry: "Try again",
} as const;

/** Doctor-language reason for a failure code; null when there is nothing useful to add. */
export function reconFailureReason(code: string | null): string | null {
  switch (code) {
    case "segmentation_not_current":
    case "segmentation_other_scan":
    case "segmented_teeth_stale":
    case "identity_not_current":
    case "rebuild_binding_mismatch":
      return "The segmentation no longer matches the current scan. Return to Segmentation to run it again.";
    case "segmented_teeth_missing":
      return "The segmented teeth for this scan are missing. Return to Segmentation to run it again.";
    case "prepared_base_missing":
      return "The prepared scan base is missing. Return to Prepare Scans to prepare the scan.";
    case "source_missing":
      return "The uploaded scan for this arch is missing.";
    case "validation_failed":
    case "rebuild_record_invalid":
      return "The rebuilt model did not pass its geometry checks.";
    default:
      return null;
  }
}

export function archSummary(state: AutoReconState, arch: ReconArch): string {
  switch (state.arches[arch].state) {
    case "ready":
      return AUTO_RECON_COPY.archComplete(arch);
    case "failed":
      return AUTO_RECON_COPY.archFailed(arch);
    case "waiting":
    case "checking":
    case "idle":
      return AUTO_RECON_COPY.archWaiting(arch);
    default:
      return AUTO_RECON_COPY.archRunning(arch);
  }
}

const REQUIRED_PROVENANCE = [
  "source_scan_sha256",
  "segmentation_artifact_sha256",
  "identity_artifact_sha256",
  "reconstruction_artifact_sha256",
  "method",
  "method_version",
] as const;

/** Review gingiva: teeth and the 0.85 mm neck are unchanged. Not a closed shell. */
export const PATIENT_GINGIVA_METHOD = "patient_gingiva_neck_0_85_v3";

export function patientGingivaReview(status: ReconServerStatus): boolean {
  const gingiva = status.artifacts?.patient_gingiva;
  if (!gingiva || gingiva.state !== "ready") return false;
  if (status.provenance?.method !== PATIENT_GINGIVA_METHOD) return false;
  if (gingiva.tooth_deviation_mm !== 0 || gingiva.cervical_band_deviation_mm !== 0) return false;
  if (status.truth_classification !== "PRESENTATION_ONLY") return false;
  // A record that claims the shell passed stays on the manufacturing gates.
  if (status.validation?.passed === true) return false;
  return true;
}

/**
 * Deterministic gate for one READY rebuild before it is shown or handed to Verify: it must be the
 * expected arch, pass server validation, be classified presentation-only, carry complete
 * provenance, be bound to the current identity artifact, and match the mesh actually served.
 * Returns null when acceptable, else a failure code. Not a clinical claim.
 */
export function rebuildRecordProblem(input: {
  arch: ReconArch;
  status: ReconServerStatus;
  identityArtifactSha256: string | null;
  meshSha256: string | null;
}): string | null {
  const { status } = input;
  if (patientGingivaReview(status)) {
    if (status.state !== "ready" || status.arch !== input.arch) return "rebuild_record_invalid";
    if (!input.identityArtifactSha256) return "identity_not_current";
    const prov = status.provenance;
    if (
      prov?.identity_artifact_sha256 !== input.identityArtifactSha256 ||
      status.dependencies?.identity_artifact_sha256 !== input.identityArtifactSha256
    ) {
      return "identity_not_current";
    }
    const recorded = status.artifacts?.rebuilt_mesh_sha256 ?? null;
    if (!recorded || !input.meshSha256 || input.meshSha256 !== recorded) return "rebuild_binding_mismatch";
    return null;
  }
  if (status.state !== "ready" || status.arch !== input.arch) return "rebuild_record_invalid";
  if (status.validation?.passed !== true) return "rebuild_record_invalid";
  if (status.truth_classification !== "PRESENTATION_ONLY") return "rebuild_record_invalid";
  const prov = status.provenance;
  if (!prov) return "rebuild_record_invalid";
  for (const key of REQUIRED_PROVENANCE) {
    if (typeof prov[key] !== "string" || !(prov[key] as string)) return "rebuild_record_invalid";
  }
  if (prov.truth_classification !== "PRESENTATION_ONLY") return "rebuild_record_invalid";
  if (!prov.parent_artifact || !prov.parameters || !prov.bounded_geometry_deviation) {
    return "rebuild_record_invalid";
  }
  if (!Array.isArray(prov.validation_findings)) return "rebuild_record_invalid";
  if (!input.identityArtifactSha256) return "identity_not_current";
  if (
    prov.identity_artifact_sha256 !== input.identityArtifactSha256 ||
    status.dependencies?.identity_artifact_sha256 !== input.identityArtifactSha256
  ) {
    return "identity_not_current";
  }
  const recorded = status.artifacts?.rebuilt_mesh_sha256 ?? null;
  if (!recorded || recorded !== prov.reconstruction_artifact_sha256)
    return "rebuild_record_invalid";
  if (!input.meshSha256 || input.meshSha256 !== recorded) return "rebuild_binding_mismatch";
  return null;
}

export interface AutoReconstructionView extends CadOperationLoaderView {
  phase: AutoReconPhase;
  /** Rebuild Scans may continue to Verify Teeth. */
  canContinue: boolean;
  /** Automatic work in flight (locks step navigation). */
  busy: boolean;
  /** Run Auto Rebuild is available. */
  canRun: boolean;
  /** Arches whose rebuilt presentation is on screen. */
  shownArches: readonly ReconArch[];
  failedArches: readonly ReconArch[];
}

function rowState(entry: ReconArchEntry): CadOperationLoaderRow["state"] {
  switch (entry.state) {
    case "ready":
      return "done";
    case "failed":
      return "failed";
    case "reconstructing":
    case "displaying":
      return "running";
    default:
      return "waiting";
  }
}

function rows(state: AutoReconState): CadOperationLoaderRow[] {
  return RECON_ARCHES.map((arch) => ({
    id: arch,
    state: rowState(state.arches[arch]),
    text: AUTO_RECON_COPY.arch(arch),
    dataState: state.arches[arch].state,
    currentStepId: state.arches[arch].stage,
  }));
}

/** The stage line follows the arch the server is actually working on. */
function activeStageLine(state: AutoReconState): string | null {
  for (const arch of RECON_ARCHES) {
    const entry = state.arches[arch];
    if (entry.state === "reconstructing" && entry.stage) return AUTO_RECON_COPY.stage[entry.stage];
  }
  for (const arch of RECON_ARCHES) {
    if (state.arches[arch].state === "displaying") return AUTO_RECON_COPY.displaying;
  }
  return null;
}

function activeStage(state: AutoReconState): string {
  for (const arch of RECON_ARCHES) {
    const entry = state.arches[arch];
    if (entry.state === "reconstructing" && entry.stage) return entry.stage;
  }
  return autoReconPhase(state);
}

export function presentAutoReconstruction(state: AutoReconState): AutoReconstructionView {
  const phase = autoReconPhase(state);
  const shownArches = RECON_ARCHES.filter((arch) => state.arches[arch].state === "ready");
  const failedArches = RECON_ARCHES.filter((arch) => state.arches[arch].state === "failed");
  const base = {
    phase,
    title: AUTO_RECON_COPY.title,
    progress: null,
    technicalDetail: null,
    stage: activeStage(state),
    rows: rows(state),
    shownArches,
    failedArches,
  };
  const quiet = {
    headline: null,
    statusLine: null,
    indeterminate: false,
    complete: false,
    failed: false,
    detail: null,
    canRetry: false,
    canContinue: false,
  };
  switch (phase) {
    case "running":
      return {
        ...base,
        ...quiet,
        visible: true,
        statusLine: activeStageLine(state),
        indeterminate: true,
        busy: true,
        canRun: false,
      };
    case "checking":
      // Reading the saved state is not a Doctor-started operation: no loader, controls wait.
      return { ...base, ...quiet, visible: false, busy: true, canRun: false };
    case "complete":
      return {
        ...base,
        ...quiet,
        visible: true,
        headline: AUTO_RECON_COPY.complete,
        progress: 1,
        complete: true,
        canContinue: true,
        busy: false,
        canRun: false,
      };
    case "failed": {
      const both = failedArches.length === RECON_ARCHES.length;
      const reason = reconFailureReason(state.arches[failedArches[0] ?? "upper"].failureCode);
      const survivor = shownArches.map((arch) => AUTO_RECON_COPY.archComplete(arch)).join(" ");
      const headline = both
        ? AUTO_RECON_COPY.bothFailed
        : AUTO_RECON_COPY.archFailed(failedArches[0]);
      const detail = both
        ? [AUTO_RECON_COPY.bothFailedDetail, reason, ...failedArches.map((arch) => state.arches[arch].failureDetail)].filter(Boolean).join(" ")
        : [survivor, reason, ...failedArches.map((arch) => state.arches[arch].failureDetail)].filter(Boolean).join(" ");
      return {
        ...base,
        ...quiet,
        visible: true,
        headline,
        failed: true,
        detail: detail || null,
        canRetry: true,
        busy: false,
        canRun: false,
      };
    }
    case "ready":
      return {
        ...base,
        ...quiet,
        visible: false,
        complete: true,
        canContinue: true,
        busy: false,
        canRun: false,
      };
    case "idle":
    default:
      return {
        ...base,
        ...quiet,
        visible: false,
        busy: false,
        canRun: archesToRun(state).length > 0,
      };
  }
}
