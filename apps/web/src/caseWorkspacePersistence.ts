/** Browser workspace continuity for refresh without inventing clinical state. */

export const ACTIVE_CASE_STORAGE_KEY = "alignerstudio.activeCaseId";
export const ACTIVE_WORKSPACE_STORAGE_KEY = "alignerstudio.activeWorkspace";
export const SCAN_ARCH_STORAGE_KEY = "alignerstudio.scanArchMode";
export const SCREEN2_STEP_STORAGE_KEY = "alignerstudio.screen2Step";

const SCREEN2_STEPS = new Set(["edit-scans", "auto-segmentation", "reconstruction", "verify"]);

export type RememberedScreen2Step =
  "edit-scans" | "auto-segmentation" | "reconstruction" | "verify";

const WORKSPACE_IDS = new Set([
  "case-intake",
  "analysis",
  "treatment-setup",
  "staging",
  "refinement",
  "validation",
  "production",
]);

export type RememberedWorkspaceId =
  | "case-intake"
  | "analysis"
  | "treatment-setup"
  | "staging"
  | "refinement"
  | "validation"
  | "production";

export function rememberActiveCaseId(caseId: string | null): void {
  try {
    if (!caseId) {
      sessionStorage.removeItem(ACTIVE_CASE_STORAGE_KEY);
      sessionStorage.removeItem(ACTIVE_WORKSPACE_STORAGE_KEY);
      return;
    }
    sessionStorage.setItem(ACTIVE_CASE_STORAGE_KEY, caseId);
  } catch {
    // Private mode / blocked storage — workspace still works for the current tab.
  }
}

export function readRememberedActiveCaseId(): string | null {
  try {
    const value = sessionStorage.getItem(ACTIVE_CASE_STORAGE_KEY);
    return value && value.trim() ? value : null;
  } catch {
    return null;
  }
}

/** Persist workflow step hint only — never clinical geometry or edits. */
export function rememberActiveWorkspace(workspace: RememberedWorkspaceId | null): void {
  try {
    if (!workspace) {
      sessionStorage.removeItem(ACTIVE_WORKSPACE_STORAGE_KEY);
      return;
    }
    if (!WORKSPACE_IDS.has(workspace)) return;
    sessionStorage.setItem(ACTIVE_WORKSPACE_STORAGE_KEY, workspace);
  } catch {
    // ignore
  }
}

export function rememberScanArchMode(caseId: string, mode: "both" | "upper" | "lower"): void {
  try {
    sessionStorage.setItem(SCAN_ARCH_STORAGE_KEY, `${caseId}:${mode}`);
  } catch {
    // Arch visibility still applies for this tab.
  }
}

export function readScanArchMode(caseId: string): "both" | "upper" | "lower" | null {
  try {
    const value = sessionStorage.getItem(SCAN_ARCH_STORAGE_KEY);
    if (!value?.startsWith(`${caseId}:`)) return null;
    const mode = value.slice(caseId.length + 1);
    if (mode === "both" || mode === "upper" || mode === "lower") return mode;
    return null;
  } catch {
    return null;
  }
}

/** Screen 2 step for this case only. Not a clinical result and not a reason to skip ahead. */
export function rememberScreen2Step(caseId: string, step: RememberedScreen2Step): void {
  try {
    if (!caseId || !SCREEN2_STEPS.has(step)) return;
    sessionStorage.setItem(SCREEN2_STEP_STORAGE_KEY, `${caseId}:${step}`);
  } catch {
    // The in-memory step still applies for this tab.
  }
}

export function readScreen2Step(caseId: string): RememberedScreen2Step | null {
  try {
    const value = sessionStorage.getItem(SCREEN2_STEP_STORAGE_KEY);
    const prefix = `${caseId}:`;
    if (!value?.startsWith(prefix)) return null;
    const step = value.slice(prefix.length);
    if (!SCREEN2_STEPS.has(step)) return null;
    return step as RememberedScreen2Step;
  } catch {
    return null;
  }
}

export function readRememberedActiveWorkspace(): RememberedWorkspaceId | null {
  try {
    const value = sessionStorage.getItem(ACTIVE_WORKSPACE_STORAGE_KEY);
    if (!value || !WORKSPACE_IDS.has(value)) return null;
    return value as RememberedWorkspaceId;
  } catch {
    return null;
  }
}

/**
 * Choose a recoverable workspace after an *explicit* Open Case action.
 * Doctor Mode startup must NOT call this automatically — Create Case is the entry surface.
 */
export function resolveRestoredWorkspace(options: {
  remembered: RememberedWorkspaceId | null;
  hasTreatment: boolean;
  hasProcessingCompleted: boolean;
}): RememberedWorkspaceId {
  const { remembered, hasTreatment, hasProcessingCompleted } = options;
  if (remembered && hasTreatment && remembered !== "case-intake" && remembered !== "analysis") {
    return remembered;
  }
  if (hasTreatment) return "treatment-setup";
  if (hasProcessingCompleted || remembered === "analysis") return "analysis";
  return remembered === "case-intake" || remembered == null ? "case-intake" : "case-intake";
}

/**
 * Product policy: fresh Doctor Mode startup always begins at Create Case.
 * Persisted case ids may remain in storage for a future explicit Open Case flow.
 * They must never auto-open and bypass Create Case.
 */
export function shouldAutoOpenRememberedCaseOnStartup(): boolean {
  return false;
}
