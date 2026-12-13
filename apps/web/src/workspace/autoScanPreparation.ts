/**
 * Screen 2 — automatic scan preparation (Upper Extrude → Clean, Lower Extrude → Clean).
 * Pure presenter: maps the persisted backend stage to doctor copy, per-arch progress and locks.
 * The real scan always stays in the viewport; this never selects geometry.
 */

export type ScanPreparationStage =
  | "NOT_PREPARED"
  | "PREPARING_SCAN"
  | "READY_FOR_MARKERS"
  | "PREPARATION_FAILED"
  | "PREPARATION_STALE";

export type AutoPrepArch = "upper" | "lower";

export interface AutoPrepStepRecord {
  operation: "extrude_base" | "cleanup" | string;
  state: "pending" | "running" | "completed" | "failed" | "skipped" | string;
  job_id?: string | null;
  output_sha256?: string | null;
}

export interface AutoPrepArchRecord {
  state: "queued" | "running" | "ready" | "failed" | string;
  run_id?: string;
  source_sha256?: string | null;
  prepared_sha256?: string | null;
  steps?: AutoPrepStepRecord[];
  error?: { code?: string; message?: string } | null;
  fixture_used?: boolean;
  extrude?: Record<string, unknown> | null;
  clean?: Record<string, unknown> | null;
}

export interface AutoPrepArchEntry {
  stage: ScanPreparationStage;
  origin: "automatic" | "manual" | null;
  manually_modified: boolean;
  reasons: string[];
  source_sha256: string | null;
  record: AutoPrepArchRecord | null;
}

export interface AutoScanPreparationStatus {
  schema?: string;
  case_id: string;
  stage: ScanPreparationStage;
  reasons: string[];
  recipe_version?: string;
  run: {
    run_id: string | null;
    active: boolean;
    current_arch: AutoPrepArch | null;
    current_step: string | null;
    /** Real checkpoint progress (0–1) of the job executing the current step. */
    current_step_progress?: number | null;
  } | null;
  arches: Record<AutoPrepArch, AutoPrepArchEntry | null>;
  /** Arches the doctor is preparing with the tools; automatic preparation never overwrites them. */
  manual_in_progress?: AutoPrepArch[];
  fixture_used: false;
}

const ARCH_ORDER: readonly AutoPrepArch[] = ["upper", "lower"];

function archName(arch: AutoPrepArch): string {
  return arch === "upper" ? "Upper" : "Lower";
}

/** The two real operations of the automatic recipe, in execution order. */
export const AUTO_PREP_STEPS = ["extrude_base", "cleanup"] as const;
export type AutoPrepStepId = (typeof AUTO_PREP_STEPS)[number];

export const AUTO_PREP_COPY = {
  title: "Automatically Prepare Scan",
  preparing: (arch: AutoPrepArch) => `Preparing ${archName(arch)} Scan`,
  ready: (arch: AutoPrepArch) => `${archName(arch)} Scan Ready`,
  pending: (arch: AutoPrepArch) => `${archName(arch)} Scan`,
  archFailed: (arch: AutoPrepArch) => `${archName(arch)} Scan · not prepared`,
  steps: {
    extrude_base: "Closing scan base",
    cleanup: "Cleaning scan",
  } satisfies Record<AutoPrepStepId, string>,
  complete: "Scan Preparation Complete",
  failed: "Preparation could not be completed",
  failedDetail: "Your scan is unchanged. Try again, or prepare it with the tools.",
  interruptedDetail:
    "Preparation stopped before it finished. Your scan is unchanged. Retry to continue.",
  retry: "Try again",
  checklistComplete: "Automation has completed scan preparation.",
} as const;

export type AutoPrepArchState = "waiting" | "preparing" | "prepared" | "failed";
export type AutoPrepStepState = "pending" | "current" | "completed" | "failed";

export interface AutoPrepStepView {
  id: AutoPrepStepId;
  label: string;
  state: AutoPrepStepState;
}

export interface AutoPrepArchView {
  arch: AutoPrepArch;
  state: AutoPrepArchState;
  text: string;
  /** Real steps of this arch — present only while it is the arch being prepared. */
  steps: AutoPrepStepView[];
}

export interface AutoScanPreparationView {
  stage: ScanPreparationStage | "UNKNOWN";
  /** Loader shown over the (still visible) real scan. */
  overlayVisible: boolean;
  title: string;
  /** Secondary line: the arch being prepared, or the final outcome. */
  headline: string | null;
  /** Small status line: the real operation currently executing. */
  statusLine: string | null;
  /** 0–1 from completed steps plus the running job's own checkpoints; null when unknown. */
  progress: number | null;
  detail: string | null;
  arches: AutoPrepArchView[];
  /** Orient/Trim/Extrude/Pinch/Sculpt/Smooth/Clean/Fit, Undo/Redo and surface edits. */
  toolsLocked: boolean;
  /**
   * Both arches were prepared by the automatic run and are unmodified: the eight tools show
   * completion checks and stay disabled. The checks never mean the doctor used a tool.
   */
  toolsCompleted: boolean;
  nextDisabled: boolean;
  canRetry: boolean;
  complete: boolean;
  /** Technical mode only — never rendered in Doctor Mode. */
  technicalDetail: string | null;
}

export interface AutoPrepPresentInput {
  status: AutoScanPreparationStatus | null;
  requestError?: string | null;
  technical?: boolean;
  /** Keep the "complete" message visible for a moment after the run finishes. */
  showCompletion?: boolean;
  /** Source hashes the workspace currently holds; a mismatching arch is never shown as prepared. */
  currentSourceShas?: Partial<Record<AutoPrepArch, string | null | undefined>>;
  /** Ready arches whose prepared scan is not in the viewport yet; completion waits for them. */
  awaitingDisplay?: readonly AutoPrepArch[];
}

function sourceIsCurrent(
  entry: AutoPrepArchEntry,
  arch: AutoPrepArch,
  current: AutoPrepPresentInput["currentSourceShas"],
): boolean {
  const expected = current?.[arch];
  if (!expected) return true;
  return entry.source_sha256 === expected;
}

function stepViews(
  record: AutoPrepArchRecord | null,
  runningStep: string | null,
): AutoPrepStepView[] {
  return AUTO_PREP_STEPS.map((id) => {
    const recorded = record?.steps?.find((step) => step.operation === id);
    let state: AutoPrepStepState = "pending";
    if (recorded?.state === "completed") state = "completed";
    else if (recorded?.state === "failed") state = "failed";
    else if (runningStep === id || recorded?.state === "running") state = "current";
    return { id, label: AUTO_PREP_COPY.steps[id], state };
  });
}

/** Per-arch truth: prepared only when the server says this arch is ready for its current source. */
export function autoPrepArchView(
  arch: AutoPrepArch,
  entry: AutoPrepArchEntry | null | undefined,
  run: AutoScanPreparationStatus["run"],
  currentSourceShas?: AutoPrepPresentInput["currentSourceShas"],
): AutoPrepArchView {
  if (!entry) return { arch, state: "failed", text: AUTO_PREP_COPY.archFailed(arch), steps: [] };
  if (!sourceIsCurrent(entry, arch, currentSourceShas)) {
    return { arch, state: "waiting", text: AUTO_PREP_COPY.pending(arch), steps: [] };
  }
  if (entry.stage === "READY_FOR_MARKERS") {
    return { arch, state: "prepared", text: AUTO_PREP_COPY.ready(arch), steps: [] };
  }
  if (entry.stage === "PREPARATION_FAILED") {
    return { arch, state: "failed", text: AUTO_PREP_COPY.archFailed(arch), steps: [] };
  }
  const current = Boolean(run?.active && run.current_arch === arch);
  if (current) {
    return {
      arch,
      state: "preparing",
      text: AUTO_PREP_COPY.pending(arch),
      steps: stepViews(entry.record, run?.current_step ?? null),
    };
  }
  return { arch, state: "waiting", text: AUTO_PREP_COPY.pending(arch), steps: [] };
}

/**
 * Prepare Scans step check, from the persisted preparation state alone: both arches ready for the
 * uploads the workspace holds (fresh, reused or manual). Whether the prepared scan is already in the
 * viewport, or the completion message is showing, never decides it.
 */
export function autoPrepRailComplete(
  status: AutoScanPreparationStatus | null,
  currentSourceShas?: AutoPrepPresentInput["currentSourceShas"],
): boolean {
  if (!status || status.stage !== "READY_FOR_MARKERS") return false;
  return ARCH_ORDER.every(
    (arch) =>
      autoPrepArchView(arch, status.arches[arch], status.run, currentSourceShas).state ===
      "prepared",
  );
}

/** Prepared-result key for one arch: set only for a completed automatic result on the current source. */
export function archPreparedKey(
  status: AutoScanPreparationStatus | null,
  arch: AutoPrepArch,
  currentSourceShas?: AutoPrepPresentInput["currentSourceShas"],
): string | null {
  const entry = status?.arches[arch];
  if (!status || !entry || entry.stage !== "READY_FOR_MARKERS" || entry.origin !== "automatic")
    return null;
  if (!sourceIsCurrent(entry, arch, currentSourceShas)) return null;
  const prepared = entry.record?.prepared_sha256;
  if (!prepared || entry.record?.state !== "ready") return null;
  return `${status.case_id}:${arch}:${prepared}`;
}

function preparationProgress(
  arches: AutoPrepArchView[],
  run: AutoScanPreparationStatus["run"],
): number {
  const total = ARCH_ORDER.length * AUTO_PREP_STEPS.length;
  let done = 0;
  for (const arch of arches) {
    if (arch.state === "prepared") {
      done += AUTO_PREP_STEPS.length;
      continue;
    }
    for (const step of arch.steps) {
      if (step.state === "completed") done += 1;
      else if (step.state === "current") {
        const value = run?.current_step_progress;
        done +=
          typeof value === "number" && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
      }
    }
  }
  return Math.max(0, Math.min(1, done / total));
}

function baseView(): Omit<AutoScanPreparationView, "stage"> {
  return {
    overlayVisible: true,
    title: AUTO_PREP_COPY.title,
    headline: null,
    statusLine: null,
    progress: null,
    detail: null,
    arches: [],
    toolsLocked: true,
    toolsCompleted: false,
    nextDisabled: true,
    canRetry: false,
    complete: false,
    technicalDetail: null,
  };
}

/**
 * ``status === null`` means the stage is not known yet (first load or request in flight):
 * editing and Next stay locked so a refresh can never look prepared.
 */
export function presentAutoScanPreparation(input: AutoPrepPresentInput): AutoScanPreparationView {
  const {
    status,
    requestError = null,
    technical = false,
    showCompletion = false,
    currentSourceShas,
    awaitingDisplay = [],
  } = input;
  if (!status) {
    const failed = Boolean(requestError);
    return {
      ...baseView(),
      stage: "UNKNOWN",
      headline: failed ? AUTO_PREP_COPY.failed : null,
      detail: failed ? AUTO_PREP_COPY.failedDetail : null,
      toolsLocked: !failed,
      canRetry: failed,
      technicalDetail: technical ? requestError : null,
    };
  }
  const run = status.run;
  const runActive = Boolean(run?.active);
  const arches = ARCH_ORDER.map((arch) =>
    autoPrepArchView(arch, status.arches[arch], run, currentSourceShas),
  );
  const errors = ARCH_ORDER.map((arch) => {
    const record = status.arches[arch]?.record;
    const reasons = status.arches[arch]?.reasons ?? [];
    if (!record?.error && reasons.length === 0) return null;
    return `${arch}: ${record?.error?.code ?? ""} ${record?.error?.message ?? reasons.join(", ")}`.trim();
  }).filter((item): item is string => Boolean(item));
  const technicalDetail = technical
    ? [requestError, ...errors, status.reasons.length ? status.reasons.join(", ") : null]
        .filter(Boolean)
        .join(" · ") || null
    : null;
  const stage = status.stage;
  const allPrepared = arches.every((arch) => arch.state === "prepared");

  if (stage === "READY_FOR_MARKERS" && allPrepared && awaitingDisplay.length > 0) {
    const last = ARCH_ORDER.filter((arch) => awaitingDisplay.includes(arch)).at(-1)!;
    return {
      ...baseView(),
      stage: "PREPARING_SCAN",
      overlayVisible: showCompletion,
      headline: AUTO_PREP_COPY.ready(last),
      progress: 1,
      arches,
      technicalDetail,
    };
  }
  if (stage === "READY_FOR_MARKERS" && allPrepared) {
    const automatic = ARCH_ORDER.every((arch) => {
      const entry = status.arches[arch];
      return entry?.origin === "automatic" && !entry.manually_modified;
    });
    return {
      ...baseView(),
      stage,
      overlayVisible: showCompletion,
      headline: AUTO_PREP_COPY.complete,
      progress: 1,
      arches,
      toolsLocked: false,
      toolsCompleted: automatic,
      nextDisabled: false,
      complete: true,
      technicalDetail,
    };
  }
  if (!runActive && (status.manual_in_progress?.length ?? 0) > 0) {
    return {
      ...baseView(),
      stage,
      overlayVisible: false,
      arches,
      toolsLocked: false,
      technicalDetail,
    };
  }
  if (stage === "PREPARATION_FAILED" || (!runActive && requestError)) {
    const interrupted = ARCH_ORDER.some((arch) =>
      status.arches[arch]?.reasons.includes("interrupted"),
    );
    return {
      ...baseView(),
      stage: stage === "READY_FOR_MARKERS" ? "PREPARATION_FAILED" : stage,
      headline: AUTO_PREP_COPY.failed,
      detail: interrupted ? AUTO_PREP_COPY.interruptedDetail : AUTO_PREP_COPY.failedDetail,
      arches,
      toolsLocked: false,
      canRetry: !status.reasons.some((reason) => reason.endsWith("_missing")),
      technicalDetail,
    };
  }
  // PREPARING_SCAN, NOT_PREPARED (about to start) and PREPARATION_STALE (about to re-run).
  const preparing = arches.find((arch) => arch.state === "preparing");
  const next = preparing ?? arches.find((arch) => arch.state !== "prepared") ?? null;
  const currentStep = preparing?.steps.find((step) => step.state === "current") ?? null;
  return {
    ...baseView(),
    stage,
    headline: next ? AUTO_PREP_COPY.preparing(next.arch) : null,
    statusLine: currentStep?.label ?? null,
    progress: preparationProgress(arches, run),
    arches,
    technicalDetail,
  };
}

/**
 * Automation leaves Prepare Scans only after the presenter says the current uploads are prepared
 * and this tab saw that run finish. A restored ready result, a failure, and Manual do not move.
 */
export function shouldAutoAdvanceToSegmentation(input: {
  mode: "manual" | "automatic";
  doctor: boolean;
  /** False until the reopened step has been applied, so a refresh cannot move first. */
  stepSettled: boolean;
  step: string;
  /** `presentAutoScanPreparation` complete and Next enabled: both arches, current sources, on screen. */
  prepareCurrent: boolean;
  /** True only when this tab saw the run reach ready. A reopened ready result stays false. */
  witnessedCompletion: boolean;
  prepareKey: string | null;
  alreadyAdvancedKey: string | null;
}): boolean {
  return (
    input.stepSettled &&
    input.mode === "automatic" &&
    input.doctor &&
    input.step === "edit-scans" &&
    input.prepareCurrent &&
    input.witnessedCompletion &&
    Boolean(input.prepareKey) &&
    input.alreadyAdvancedKey !== input.prepareKey
  );
}

/** The frontend starts a run only for these stages; failures wait for an explicit retry. */
export function shouldAutoStartPreparation(status: AutoScanPreparationStatus | null): boolean {
  if (!status || status.run?.active || (status.manual_in_progress?.length ?? 0) > 0) return false;
  return status.stage === "NOT_PREPARED" || status.stage === "PREPARATION_STALE";
}

/** Prepared SHA per arch once both arches are ready — the key for the final refit. */
export function preparedShaKey(status: AutoScanPreparationStatus | null): string | null {
  if (!status || status.stage !== "READY_FOR_MARKERS") return null;
  const parts = ARCH_ORDER.map((arch) => {
    const entry = status.arches[arch];
    return entry?.record?.prepared_sha256 ?? entry?.source_sha256 ?? "manual";
  });
  return `${status.case_id}:${parts.join(":")}`;
}

/** Words that must never reach Doctor Mode copy. */
export const DOCTOR_FORBIDDEN_TERMS = [
  "R14",
  "MeshLib",
  "fixture",
  "SHA",
  "pointops",
  "backend",
  "job",
  "algorithm",
  "boundary-derived",
  "artifact",
  "STL",
  "JSON",
  "CUDA",
  "pipeline",
  "Loading",
  "Working",
  "Processing",
] as const;
