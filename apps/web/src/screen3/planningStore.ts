/**
 * Screen 3 planning store: the authoritative server snapshot plus ephemeral UI state.
 *
 * - Snapshot (`session`, `frames`, `plan`, `staging`, `history`, `validation`) only ever
 *   comes from `/treatment/v2` and is replaced as one consistent set: plan, staging and
 *   history are all for `session.head_version_id`, or the set is re-read.
 * - UI state (`selection`, `stageIndex`, `preview`) never reaches the server and never
 *   changes the snapshot. A preview pose is dropped as soon as a new head arrives.
 * - Every mutation sends the head version the client last read as `base_version_id`.
 *   Mutations are serialized; a 409 `version_conflict` re-reads the snapshot and is
 *   reported, never silently retried against the new head.
 * - Pose edits of LOCKED, EXCLUDED or REQUIRES_REVIEW teeth are refused locally with the
 *   server's error codes; a server-side refusal of the same kind re-reads the snapshot.
 * - Clinical DOFs are only displayed from the server's derived view; the client keeps no
 *   DOF, Euler or yaw state of its own.
 * - A batch is one atomic server version; it is refused locally (whole batch) if any of
 *   its teeth would be refused. History (undo/redo/restore) exists only on the server.
 * - Validation is kept only for the head staging; a response for another staging, or one
 *   overtaken by a later response, is dropped.
 */

import { useStore } from "zustand";
import { createStore, type StoreApi } from "zustand/vanilla";
import { Screen3ApiError, type Screen3Api } from "./api";
import { batchRefusals, poseEditRefusal } from "./movement";
import type {
  ApiErrorDetail,
  AssignableRole,
  BatchItem,
  ClinicalDofsInput,
  CompareDocument,
  EditResult,
  FramesDocument,
  HistoryDocument,
  IncrementSource,
  PlanDocument,
  QuatWire,
  ResetTargets,
  SessionSummary,
  StagingDocument,
  StagingLimitsEditRequest,
  ToothRef,
  ToothStatusChangeValue,
  ToothView,
  TimingWindowAssignment,
  ValidationDocument,
  ValidationState,
  Vec3Wire,
  VersionView,
} from "./types";

export type PlanningPhase =
  "idle" | "loading" | "ready" | "no_session" | "legacy_session" | "unavailable" | "error";

export type MutationKind =
  | "create_session"
  | "numeric_edit"
  | "increment_edit"
  | "role_edit"
  | "timing_windows_edit"
  | "staging_limits_edit"
  | "tooth_status_change"
  | "absent_tooth_confirmation"
  | "batch_edit"
  | "reset"
  | "undo"
  | "redo"
  | "restore"
  | "regenerate_staging";

/** Ephemeral pose shown while dragging; the pivot stays the plan's. Never sent. */
export interface PreviewPose {
  rotation_wxyz: QuatWire;
  translation_mm: Vec3Wire;
}

export interface PlanningError {
  operation: string;
  status: number;
  code: string;
  message: string;
  detail: ApiErrorDetail;
}

export interface ConflictInfo {
  operation: MutationKind;
  attemptedBaseVersionId: string;
  headVersionId: string | null;
}

export interface CommitInfo {
  operation: MutationKind;
  version: VersionView;
  idempotent: boolean;
  changedTeeth: ToothRef[];
  stagingId: string | null;
}

export interface PlanningState {
  caseId: string;
  phase: PlanningPhase;
  refreshing: boolean;
  session: SessionSummary | null;
  frames: FramesDocument | null;
  plan: PlanDocument | null;
  staging: StagingDocument | null;
  history: HistoryDocument | null;
  validation: ValidationState | ValidationDocument | null;
  comparison: CompareDocument | null;
  lastCommit: CommitInfo | null;
  mutating: MutationKind | null;
  lastError: PlanningError | null;
  conflict: ConflictInfo | null;
  selection: ToothRef[];
  stageIndex: number;
  preview: Readonly<Record<ToothRef, PreviewPose>>;
}

export type MutationOutcome =
  | {
      status: "committed";
      version: VersionView;
      idempotent: boolean;
      changedTeeth: ToothRef[];
    }
  | { status: "created"; reopened: boolean }
  | { status: "staging_regenerated"; stagingId: string | null; summaryUpdated: boolean }
  | { status: "conflict"; attemptedBaseVersionId: string; headVersionId: string | null }
  | { status: "rejected"; error: PlanningError }
  | { status: "refused"; reason: string };

export type SelectionMode = "replace" | "add" | "toggle";

export interface PlanningStore {
  readonly store: StoreApi<PlanningState>;
  getState(): PlanningState;
  subscribe: StoreApi<PlanningState>["subscribe"];
  /** First load or reopen: resets UI state, then reads the authoritative session. */
  open(): Promise<void>;
  /** Re-read the authoritative snapshot; UI state is kept where still valid. */
  refresh(): Promise<void>;
  createSession(input: {
    expectedReviewSha256?: string;
    unitsConfirmedByDoctor: boolean;
    handoffMode?: "automatic_review";
    replaceExisting?: boolean;
  }): Promise<MutationOutcome>;
  numericEdit(toothRef: ToothRef, dofs: ClinicalDofsInput): Promise<MutationOutcome>;
  incrementEdit(
    toothRef: ToothRef,
    rotationWxyz: QuatWire,
    translationMm: Vec3Wire,
    source: IncrementSource,
  ): Promise<MutationOutcome>;
  roleEdit(toothRef: ToothRef, role: AssignableRole): Promise<MutationOutcome>;
  timingWindowsEdit(windows: TimingWindowAssignment[]): Promise<MutationOutcome>;
  stagingLimitsEdit(settings: Omit<StagingLimitsEditRequest, "base_version_id">): Promise<MutationOutcome>;
  changeToothStatus(fdiNumber: number, status: ToothStatusChangeValue): Promise<MutationOutcome>;
  confirmAbsentTooth(fdiNumber: number): Promise<MutationOutcome>;
  batchEdit(items: BatchItem[], description?: string): Promise<MutationOutcome>;
  reset(targets: ResetTargets): Promise<MutationOutcome>;
  undo(): Promise<MutationOutcome>;
  redo(): Promise<MutationOutcome>;
  restore(targetVersionId: string): Promise<MutationOutcome>;
  regenerateStaging(): Promise<MutationOutcome>;
  submitValidation(options?: { retryFailed?: boolean }): Promise<ValidationDocument | null>;
  refreshValidation(): Promise<ValidationDocument | null>;
  compare(versionA: string, versionB: string): Promise<CompareDocument | null>;
  select(refs: ToothRef | readonly ToothRef[], mode?: SelectionMode): void;
  clearSelection(): void;
  setStageIndex(index: number): void;
  setPreview(toothRef: ToothRef, pose: PreviewPose): void;
  clearPreview(toothRef?: ToothRef): void;
}

const DOF_FIELDS = [
  "mesial_mm",
  "facial_mm",
  "extrusion_mm",
  "tip_deg",
  "torque_deg",
  "rotation_deg",
] as const;
const REFRESH_CODES = new Set([
  "screen2_acceptance_changed",
  "legacy_session_present",
  "session_not_found",
  "unsupported_format",
  "unreadable",
  "network_error",
  "tooth_locked",
  "tooth_excluded",
  "tooth_frame_requires_review",
  "tooth_frame_missing",
]);
const MAX_SNAPSHOT_ATTEMPTS = 3;

function initialState(caseId: string): PlanningState {
  return {
    caseId,
    phase: "idle",
    refreshing: false,
    session: null,
    frames: null,
    plan: null,
    staging: null,
    history: null,
    validation: null,
    comparison: null,
    lastCommit: null,
    mutating: null,
    lastError: null,
    conflict: null,
    selection: [],
    stageIndex: 0,
    preview: {},
  };
}

function toError(operation: string, error: unknown): PlanningError {
  if (error instanceof Screen3ApiError) {
    return {
      operation,
      status: error.status,
      code: error.code,
      message: error.message,
      detail: error.detail,
    };
  }
  const message = error instanceof Error ? error.message : String(error);
  return {
    operation,
    status: 0,
    code: "client_error",
    message,
    detail: { code: "client_error", message },
  };
}

function finite(values: readonly unknown[], size: number): boolean {
  return values.length === size && values.every((v) => typeof v === "number" && Number.isFinite(v));
}

export function headVersionId(state: PlanningState): string | null {
  return state.session?.head_version_id ?? null;
}

export function toothView(state: PlanningState, toothRef: ToothRef): ToothView | null {
  return state.plan?.teeth.find((tooth) => tooth.tooth_ref === toothRef) ?? null;
}

/** Server error code a pose edit of this tooth would get, from the head snapshot; or null. */
export function poseRefusal(state: PlanningState, toothRef: ToothRef): string | null {
  return poseEditRefusal(toothView(state, toothRef), state.frames?.tooth_frames[toothRef]);
}

/** Teeth a batch of pose items would be refused for (server codes); empty when allowed. */
export function batchItemRefusals(
  state: PlanningState,
  items: readonly BatchItem[],
): { tooth_ref: ToothRef; code: string }[] {
  const posed: ToothRef[] = [];
  for (const item of items) {
    if (item.kind === "numeric" || item.kind === "increment") posed.push(item.tooth_ref);
    else if (item.kind === "reset" && item.tooth_refs !== "ALL") posed.push(...item.tooth_refs);
  }
  const refusals = batchRefusals([...new Set(posed)], (ref) => ({
    tooth: toothView(state, ref),
    frame: state.frames?.tooth_frames[ref],
  }));
  for (const item of items) {
    if (item.kind !== "role") continue;
    const code = poseRefusal(state, item.tooth_ref);
    if (code === "tooth_excluded" || code === "tooth_frame_requires_review") {
      refusals.push({ tooth_ref: item.tooth_ref, code });
    }
  }
  return refusals;
}

const VALIDATION_RANK: Record<string, number> = {
  NONE: 0,
  PENDING: 1,
  RUNNING: 2,
  FAILED: 3,
  COMPLETE: 3,
  STALE: 4,
};

/**
 * The fresher of two validation views of the same staging. A session summary can lag a
 * polled result (or lead it, after another client retried), so neither always wins.
 */
export function newerValidation<T extends ValidationState>(
  previous: T | null,
  next: T | null,
  stagingId: string,
): T | null {
  const ours = (doc: T | null): doc is T => doc !== null && doc.staging_id === stagingId;
  if (!ours(previous)) return ours(next) ? next : null;
  if (!ours(next)) return previous;
  const submitted = (doc: T) => doc.submitted_at ?? "";
  if (submitted(next) !== submitted(previous)) {
    return submitted(next) > submitted(previous) ? next : previous;
  }
  return (VALIDATION_RANK[next.state] ?? 0) > (VALIDATION_RANK[previous.state] ?? 0)
    ? next
    : previous;
}

export function mutationsAllowed(state: PlanningState): boolean {
  return (
    state.phase === "ready" &&
    state.session?.mutations_allowed === true &&
    state.session.status === "ACTIVE" &&
    state.plan !== null &&
    state.plan.version_id === state.session.head_version_id
  );
}

export function createPlanningStore(api: Screen3Api): PlanningStore {
  const store = createStore<PlanningState>(() => initialState(api.caseId));
  const set = store.setState;
  const get = store.getState;
  const planCache = new Map<string, PlanDocument>();
  const stagingCache = new Map<string, StagingDocument>();
  let generation = 0;
  let queue: Promise<unknown> = Promise.resolve();
  let validationRequests = 0;
  let validationApplied = 0;

  const clearSnapshot = (): Partial<PlanningState> => {
    planCache.clear();
    stagingCache.clear();
    return {
      session: null,
      frames: null,
      plan: null,
      staging: null,
      history: null,
      validation: null,
      comparison: null,
      selection: [],
      stageIndex: 0,
      preview: {},
    };
  };

  async function readSnapshot(initialSession?: SessionSummary): Promise<void> {
    const token = ++generation;
    set((state) => ({ refreshing: true, phase: state.phase === "ready" ? "ready" : "loading" }));
    try {
      let firstAttempt = true;
      for (let attempt = 0; attempt < MAX_SNAPSHOT_ATTEMPTS; attempt += 1) {
        const session =
          firstAttempt && initialSession ? initialSession : await api.getSession();
        firstAttempt = false;
        if (token !== generation) return;
        if (session.legacy_session_present) {
          set({ ...clearSnapshot(), session, phase: "legacy_session" });
          return;
        }
        if (session.state === "NONE") {
          set({ ...clearSnapshot(), session, phase: "no_session" });
          return;
        }
        if (session.state !== "LOADED" || !session.session_id || !session.head_version_id) {
          set({ ...clearSnapshot(), session, phase: "unavailable" });
          return;
        }
        const previous = get();
        const sameSession = previous.session?.session_id === session.session_id;
        if (!sameSession) {
          planCache.clear();
          stagingCache.clear();
        }
        const head = session.head_version_id;
        const reuseFrames = sameSession && previous.frames?.session_id === session.session_id;
        const [frames, plan, staging, history] = await Promise.all([
          reuseFrames && previous.frames ? previous.frames : api.getFrames(),
          planCache.get(head) ?? api.getPlan(head),
          stagingCache.get(head) ?? api.getStaging(head),
          api.getHistory(),
        ]);
        if (token !== generation) return;
        const consistent =
          plan.version_id === head &&
          staging.version_id === head &&
          history.head_version_id === head &&
          [frames, plan, staging, history].every((doc) => doc.session_id === session.session_id);
        if (!consistent) continue;
        planCache.set(head, plan);
        stagingCache.set(head, staging);
        const refs = new Set(plan.teeth.map((tooth) => tooth.tooth_ref));
        const headChanged = previous.plan?.version_id !== head;
        const atTarget =
          previous.staging !== null && previous.stageIndex === previous.staging.stage_count - 1;
        set({
          phase: "ready",
          session,
          frames,
          plan,
          staging,
          history,
          validation: newerValidation<ValidationState | ValidationDocument>(
            previous.validation,
            session.validation_state ?? null,
            staging.staging_id,
          ),
          selection: sameSession ? previous.selection.filter((ref) => refs.has(ref)) : [],
          stageIndex: !sameSession
            ? 0
            : headChanged && atTarget
              ? staging.stage_count - 1
              : Math.min(Math.max(previous.stageIndex, 0), staging.stage_count - 1),
          preview: headChanged || !sameSession ? {} : previous.preview,
          comparison: sameSession ? previous.comparison : null,
        });
        return;
      }
      set({
        phase: "error",
        lastError: toError("refresh", new Error("snapshot_inconsistent")),
      });
    } catch (error) {
      if (token !== generation) return;
      const info = toError("refresh", error);
      if (info.code === "session_not_found") {
        set({ ...clearSnapshot(), phase: "no_session", lastError: info });
      } else if (info.code === "legacy_session_present") {
        set({ ...clearSnapshot(), phase: "legacy_session", lastError: info });
      } else {
        set({ phase: "error", lastError: info });
      }
    } finally {
      if (token === generation) set({ refreshing: false });
    }
  }

  /** A validation response applies only to the head staging and only if no later one did. */
  function acceptValidation(ticket: number, doc: ValidationDocument): void {
    if (ticket < validationApplied) return;
    if (get().staging?.staging_id !== doc.staging_id) return;
    validationApplied = ticket;
    set({ validation: doc });
  }

  function enqueue<T>(task: () => Promise<T>): Promise<T> {
    const next = queue.then(task, task);
    queue = next.catch(() => undefined);
    return next;
  }

  function refuse(
    operation: string,
    reason: string,
    extra: Record<string, unknown> = {},
  ): MutationOutcome {
    set({
      lastError: toError(
        operation,
        new Screen3ApiError(0, { ...extra, code: reason, message: reason }),
      ),
    });
    return { status: "refused", reason };
  }

  async function failure(
    kind: MutationKind,
    base: string,
    error: unknown,
  ): Promise<MutationOutcome> {
    const info = toError(kind, error);
    if (info.code === "version_conflict") {
      const headVersionId =
        typeof info.detail.head_version_id === "string" ? info.detail.head_version_id : null;
      set({
        lastError: info,
        conflict: { operation: kind, attemptedBaseVersionId: base, headVersionId },
      });
      await readSnapshot();
      return { status: "conflict", attemptedBaseVersionId: base, headVersionId };
    }
    set({ lastError: info });
    if (REFRESH_CODES.has(info.code)) await readSnapshot();
    return { status: "rejected", error: info };
  }

  /** Serialized, head-based mutation: preconditions, request, then a fresh snapshot. */
  function mutate<R>(
    kind: MutationKind,
    send: (base: string, state: PlanningState) => Promise<R> | MutationOutcome,
    succeed: (result: R) => MutationOutcome,
  ): Promise<MutationOutcome> {
    return enqueue(async () => {
      const state = get();
      if (state.phase !== "ready" || !state.session?.head_version_id || !state.plan) {
        return refuse(kind, "session_not_loaded");
      }
      if (!mutationsAllowed(state)) return refuse(kind, "mutations_not_allowed");
      const base = state.session.head_version_id;
      const request = send(base, state);
      if (!(request instanceof Promise)) return request;
      set({ mutating: kind, lastError: null, conflict: null });
      try {
        const outcome = succeed(await request);
        await readSnapshot();
        return outcome;
      } catch (error) {
        return failure(kind, base, error);
      } finally {
        set({ mutating: null });
      }
    });
  }

  function edit(
    kind: MutationKind,
    send: (base: string, state: PlanningState) => Promise<EditResult> | MutationOutcome,
  ): Promise<MutationOutcome> {
    return mutate(kind, send, (result) => {
      const changedTeeth = result.changed_teeth.map((tooth) => tooth.tooth_ref);
      set({
        lastCommit: {
          operation: kind,
          version: result.version,
          idempotent: result.idempotent,
          changedTeeth,
          stagingId: result.staging.staging_id,
        },
        validation: result.validation_state,
      });
      return {
        status: "committed",
        version: result.version,
        idempotent: result.idempotent,
        changedTeeth,
      };
    });
  }

  const planner: PlanningStore = {
    store,
    getState: get,
    subscribe: store.subscribe,

    async open() {
      set({ selection: [], stageIndex: 0, preview: {}, lastError: null, conflict: null });
      await readSnapshot();
    },

    refresh: readSnapshot,

    createSession(input) {
      return enqueue(async () => {
        if (input.unitsConfirmedByDoctor !== true && input.handoffMode !== "automatic_review") {
          return refuse("create_session", "units_not_declared");
        }
        if (!input.expectedReviewSha256 && input.handoffMode !== "automatic_review") {
          return refuse("create_session", "review_sha256_required");
        }
        set({ mutating: "create_session", lastError: null });
        try {
          const summary = await api.createSession({
            expected_review_sha256: input.expectedReviewSha256,
            declared_units: "mm",
            units_declared_by: input.handoffMode === "automatic_review" ? "system" : "doctor",
            handoff_mode: input.handoffMode,
            replace_existing: input.replaceExisting === true,
          });
          set({ selection: [], stageIndex: 0, preview: {} });
          await readSnapshot(summary);
          return { status: "created", reopened: summary.created === false };
        } catch (error) {
          const info = toError("create_session", error);
          set({ lastError: info });
          return { status: "rejected", error: info };
        } finally {
          set({ mutating: null });
        }
      });
    },

    numericEdit(toothRef, dofs) {
      return edit("numeric_edit", (base, state) => {
        const refusal = poseRefusal(state, toothRef);
        if (refusal) return refuse("numeric_edit", refusal);
        const values = DOF_FIELDS.map((field) => dofs[field]);
        if (!finite(values, DOF_FIELDS.length)) return refuse("numeric_edit", "dofs_invalid");
        const full = Object.fromEntries(DOF_FIELDS.map((field) => [field, dofs[field]]));
        return api.numericEdit({
          base_version_id: base,
          tooth_ref: toothRef,
          dofs: full as unknown as ClinicalDofsInput,
          convention_config_id: state.plan!.convention_config.config_id,
        });
      });
    },

    incrementEdit(toothRef, rotationWxyz, translationMm, source) {
      return edit("increment_edit", (base, state) => {
        const refusal = poseRefusal(state, toothRef);
        if (refusal) return refuse("increment_edit", refusal);
        if (!finite(rotationWxyz, 4) || !finite(translationMm, 3)) {
          return refuse("increment_edit", "increment_invalid");
        }
        return api.incrementEdit({
          base_version_id: base,
          tooth_ref: toothRef,
          frame: "CURRENT_TOOTH_FRAME",
          rotation_wxyz: [...rotationWxyz],
          translation_mm: [...translationMm],
          source,
        });
      });
    },

    roleEdit(toothRef, role) {
      return edit("role_edit", (base, state) => {
        const refusal = poseRefusal(state, toothRef);
        if (refusal === "tooth_excluded" || refusal === "tooth_frame_requires_review") {
          return refuse("role_edit", refusal);
        }
        return api.roleEdit({ base_version_id: base, tooth_ref: toothRef, role });
      });
    },

    timingWindowsEdit(windows) {
      return edit("timing_windows_edit", (base, state) => {
        if (windows.length === 0) return refuse("timing_windows_edit", "timing_window_empty");
        const seen = new Set<ToothRef>();
        for (const assignment of windows) {
          if (seen.has(assignment.tooth_ref)) {
            return refuse("timing_windows_edit", "timing_window_duplicate_tooth");
          }
          seen.add(assignment.tooth_ref);
          const tooth = state.plan?.teeth.find((item) => item.tooth_ref === assignment.tooth_ref);
          if (!tooth) return refuse("timing_windows_edit", "tooth_not_in_version");
          if (tooth.role !== "ACTIVE" || !tooth.pose_editable) {
            return refuse("timing_windows_edit", "timing_window_requires_moving_active_tooth");
          }
          const window = assignment.timing_window;
          if (
            window !== null &&
            (window.length !== 2 ||
              !window.every((value) => Number.isSafeInteger(value) && value >= 1 && value <= 256) ||
              window[0] > window[1])
          ) {
            return refuse("timing_windows_edit", "timing_window_invalid");
          }
        }
        return api.timingWindowsEdit({ base_version_id: base, windows });
      });
    },

    stagingLimitsEdit(settings) {
      return edit("staging_limits_edit", (base) =>
        api.stagingLimitsEdit({ base_version_id: base, ...settings }),
      );
    },

    changeToothStatus(fdiNumber, status) {
      return edit("tooth_status_change", (base, state) => {
        const tooth = state.plan?.teeth.find((item) => item.accepted_fdi === fdiNumber);
        if (!tooth?.status) return refuse("tooth_status_change", "fdi_identity_not_accepted");
        if (tooth.status.status === status) return refuse("tooth_status_change", "edit_no_change");
        return api.toothStatusEdit({
          base_version_id: base,
          fdi_number: fdiNumber,
          status,
        });
      });
    },

    confirmAbsentTooth(fdiNumber) {
      return edit("absent_tooth_confirmation", (base, state) => {
        const plan = state.plan;
        if (!plan) return refuse("absent_tooth_confirmation", "session_not_loaded");
        if ((plan.tooth_statuses ?? []).some((item) => item.fdi_number === fdiNumber)) {
          return refuse("absent_tooth_confirmation", "absent_fdi_is_scan_identity");
        }
        if ((plan.absent_teeth ?? []).some((item) => item.fdi_number === fdiNumber)) {
          return refuse("absent_tooth_confirmation", "absent_fdi_already_confirmed");
        }
        return api.confirmAbsentTooth({
          base_version_id: base,
          fdi_number: fdiNumber,
          doctor_confirmed: true,
        });
      });
    },

    batchEdit(items, description) {
      return edit("batch_edit", (base, state) => {
        if (items.length === 0) return refuse("batch_edit", "batch_empty");
        const refusals = batchItemRefusals(state, items);
        if (refusals.length > 0) {
          const code = refusals[0].code;
          return refuse("batch_edit", code, {
            tooth_refs: refusals.filter((item) => item.code === code).map((item) => item.tooth_ref),
            refusals,
          });
        }
        return api.batchEdit({
          base_version_id: base,
          items,
          ...(description ? { description } : {}),
        });
      });
    },

    reset(targets) {
      return edit("reset", (base) => {
        if (targets !== "ALL" && targets.length === 0) return refuse("reset", "reset_empty");
        return api.reset({
          base_version_id: base,
          tooth_refs: targets === "ALL" ? "ALL" : [...targets],
        });
      });
    },

    undo() {
      return edit("undo", (base) => api.undo({ base_version_id: base }));
    },

    redo() {
      return edit("redo", (base) => api.redo({ base_version_id: base }));
    },

    restore(targetVersionId) {
      return edit("restore", (base) =>
        api.restore({ base_version_id: base, target_version_id: targetVersionId }),
      );
    },

    regenerateStaging() {
      return mutate(
        "regenerate_staging",
        (base) => api.regenerateStaging({ base_version_id: base }),
        (result) => {
          set({ validation: result.validation_state });
          return {
            status: "staging_regenerated",
            stagingId: result.staging.staging_id,
            summaryUpdated: result.summary_updated,
          };
        },
      );
    },

    async submitValidation(options = {}) {
      const stagingId = get().staging?.staging_id;
      if (!stagingId) return null;
      const ticket = ++validationRequests;
      try {
        const doc = await api.submitValidation({
          staging_id: stagingId,
          retry_failed: options.retryFailed === true,
        });
        acceptValidation(ticket, doc);
        return doc;
      } catch (error) {
        const info = toError("submit_validation", error);
        set({ lastError: info });
        if (REFRESH_CODES.has(info.code) || info.code === "staging_not_current")
          await readSnapshot();
        return null;
      }
    },

    async refreshValidation() {
      const stagingId = get().staging?.staging_id;
      if (!stagingId) return null;
      const ticket = ++validationRequests;
      try {
        const doc = await api.getValidation(stagingId);
        acceptValidation(ticket, doc);
        return doc;
      } catch (error) {
        set({ lastError: toError("validation", error) });
        return null;
      }
    },

    async compare(versionA, versionB) {
      try {
        const doc = await api.compare(versionA, versionB);
        set({ comparison: doc });
        return doc;
      } catch (error) {
        set({ lastError: toError("compare", error) });
        return null;
      }
    },

    select(refs, mode = "replace") {
      const known = new Set(get().plan?.teeth.map((tooth) => tooth.tooth_ref) ?? []);
      const requested = (typeof refs === "string" ? [refs] : [...refs]).filter((ref) =>
        known.has(ref),
      );
      const current = get().selection;
      let next: ToothRef[];
      if (mode === "replace") next = [...new Set(requested)];
      else if (mode === "add") next = [...new Set([...current, ...requested])];
      else {
        next = [...current];
        for (const ref of requested) {
          const at = next.indexOf(ref);
          if (at >= 0) next.splice(at, 1);
          else next.push(ref);
        }
      }
      if (next.length !== current.length || next.some((ref, i) => ref !== current[i])) {
        set({ selection: next });
      }
    },

    clearSelection() {
      if (get().selection.length > 0) set({ selection: [] });
    },

    setStageIndex(index) {
      const count = get().staging?.stage_count ?? 0;
      if (!Number.isInteger(index) || count === 0) return;
      const clamped = Math.min(Math.max(index, 0), count - 1);
      if (clamped !== get().stageIndex) set({ stageIndex: clamped });
    },

    setPreview(toothRef, pose) {
      const tooth = toothView(get(), toothRef);
      if (!tooth || !tooth.pose_editable) return;
      if (!finite(pose.rotation_wxyz, 4) || !finite(pose.translation_mm, 3)) return;
      set({
        preview: {
          ...get().preview,
          [toothRef]: {
            rotation_wxyz: [...pose.rotation_wxyz],
            translation_mm: [...pose.translation_mm],
          },
        },
      });
    },

    clearPreview(toothRef) {
      const preview = get().preview;
      if (toothRef === undefined) {
        if (Object.keys(preview).length > 0) set({ preview: {} });
        return;
      }
      if (!(toothRef in preview)) return;
      const next = { ...preview };
      delete next[toothRef];
      set({ preview: next });
    },
  };
  return planner;
}

/** React binding; components re-render only when the selected slice changes. */
export function usePlanningState<T>(
  planning: PlanningStore,
  selector: (state: PlanningState) => T,
): T {
  return useStore(planning.store, selector);
}
