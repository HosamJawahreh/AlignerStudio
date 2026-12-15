/**
 * Prepare Screen 3 from a current review or an explicit planning-only automatic draft. It opens
 * the case's format-2 session, or creates one against the supplied review hash, then warms the
 * teeth and gingiva the workspace draws first so the workspace opens on Stage 0 without another
 * loading screen. Automatic drafts remain non-clinical and never count as doctor acceptance.
 *
 * A legacy session is never archived here; the workspace asks for that explicitly.
 */

import {
  createScreen3Api,
  Screen3ApiError,
  type ArchContextGeometry,
  type Screen3Api,
} from "./api";
import { browserGeometryStore, GeometryCache, GeometryCacheError } from "./geometryCache";
import { createPlanningStore } from "./planningStore";
import type { Arch } from "./types";

export type PreparePlanStep = "plan" | "teeth" | "gingiva";

export interface PreparePlanProgress {
  step: PreparePlanStep;
  state: "running" | "done";
}

export type PreparePlanResult =
  | { status: "ready"; sessionId: string; created: boolean }
  | { status: "legacy" }
  | { status: "failed"; code: string };

export interface PreparePlanOptions {
  caseId: string;
  reviewSha256?: string;
  api?: Screen3Api;
  cache?: GeometryCache;
  onProgress?: (progress: PreparePlanProgress) => void;
  handoffMode?: "automatic_review";
}

let sharedGeometryCache: GeometryCache | null = null;

/** The geometry cache shared by plan preparation and the treatment workspace. */
export function sharedGeometry(): GeometryCache {
  sharedGeometryCache ??= new GeometryCache({ persistent: browserGeometryStore() });
  return sharedGeometryCache;
}

const contextCaches = new WeakMap<
  GeometryCache,
  Map<string, Promise<ArchContextGeometry | null>>
>();
const CONTEXT_CACHE_SIZE = 4;

/**
 * Arch context of a session, fetched once per session and arch (presentation only). Kept
 * beside the crown cache it is drawn with, so preparation and the workspace share it.
 */
export function sessionArchContext(
  cache: GeometryCache,
  api: Screen3Api,
  sessionId: string,
  arch: Arch,
  prepare = false,
): Promise<ArchContextGeometry | null> {
  let contextCache = contextCaches.get(cache);
  if (!contextCache) {
    contextCache = new Map();
    contextCaches.set(cache, contextCache);
  }
  const key = `${sessionId}:${arch}`;
  const cached = contextCache.get(key);
  if (cached) return cached;
  const entries = contextCache;
  let task: Promise<ArchContextGeometry | null>;
  task = api.getArchContext(arch, prepare).then(
    (context) => {
      if (context === null && entries.get(key) === task) entries.delete(key);
      return context;
    },
    (error: unknown) => {
      if (entries.get(key) === task) entries.delete(key);
      throw error;
    },
  );
  contextCache.set(key, task);
  while (contextCache.size > CONTEXT_CACHE_SIZE) {
    contextCache.delete(contextCache.keys().next().value as string);
  }
  return task;
}

export async function preparePlan({
  caseId,
  reviewSha256,
  api = createScreen3Api({ caseId }),
  cache = sharedGeometry(),
  onProgress,
  handoffMode,
}: PreparePlanOptions): Promise<PreparePlanResult> {
  const planning = createPlanningStore(api);
  onProgress?.({ step: "plan", state: "running" });
  await planning.open();
  let state = planning.getState();
  let created = false;
  if (state.phase === "legacy_session") return { status: "legacy" };
  if (state.phase === "no_session") {
    const outcome = await planning.createSession({
      expectedReviewSha256: handoffMode === "automatic_review" ? undefined : reviewSha256,
      unitsConfirmedByDoctor: handoffMode !== "automatic_review",
      handoffMode,
    });
    if (outcome.status === "rejected") return { status: "failed", code: outcome.error.code };
    if (outcome.status === "refused") return { status: "failed", code: outcome.reason };
    created = outcome.status === "created" && !outcome.reopened;
    state = planning.getState();
  }
  const sessionId = state.phase === "ready" ? state.session?.session_id : null;
  if (!sessionId || !state.plan) {
    return { status: "failed", code: state.lastError?.code ?? state.phase };
  }
  onProgress?.({ step: "plan", state: "done" });

  onProgress?.({ step: "teeth", state: "running" });
  try {
    await cache.loadSession(api);
  } catch (error) {
    const code =
      error instanceof GeometryCacheError || error instanceof Screen3ApiError
        ? error.code
        : "geometry_unavailable";
    return { status: "failed", code };
  }
  onProgress?.({ step: "teeth", state: "done" });

  const arches = (["upper", "lower"] as const).filter((arch) =>
    state.plan!.teeth.some((tooth) => tooth.arch === arch),
  );
  onProgress?.({ step: "gingiva", state: "running" });
  try {
    const contexts = await Promise.all(
      arches.map((arch) => sessionArchContext(cache, api, sessionId, arch, true)),
    );
    if (contexts.some((context) => context === null)) {
      return { status: "failed", code: "final_case_context_unavailable" };
    }
  } catch (error) {
    const code = error instanceof Screen3ApiError ? error.code : "final_case_context_unavailable";
    return { status: "failed", code };
  }
  onProgress?.({ step: "gingiva", state: "done" });
  return { status: "ready", sessionId, created };
}
