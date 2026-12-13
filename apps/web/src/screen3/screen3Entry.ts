/**
 * When the application shows the Screen 3 (format-2) workspace instead of the legacy
 * treatment shell, and the reopen probe used after a browser refresh.
 *
 * Entry is a current Screen 2 acceptance, a planning-only automatic draft, or a format-2
 * session the server already holds for the case. Reopen only restores a loaded format-2
 * session (`ACTIVE` or `STALE_SOURCE`); without one, startup stays at Create Case.
 */

import { createScreen3Api, type FetchLike } from "./api";
import type { SessionSummary } from "./types";

export type Screen3WorkspaceId = "treatment-setup" | "staging";

const SCREEN3_WORKSPACES: ReadonlySet<string> = new Set(["treatment-setup", "staging"]);

export function isScreen3Workspace(workspace: string | null | undefined): boolean {
  return workspace != null && SCREEN3_WORKSPACES.has(workspace);
}

export function shouldMountScreen3(input: {
  workspace: string;
  activeCaseId: string | null;
  screen2AcceptedCurrent: boolean;
  automaticPlanningHandoffCurrent: boolean;
  format2CaseId: string | null;
}): boolean {
  if (!input.activeCaseId || !isScreen3Workspace(input.workspace)) return false;
  return (
    input.screen2AcceptedCurrent ||
    input.automaticPlanningHandoffCurrent ||
    input.format2CaseId === input.activeCaseId
  );
}

/** The remembered workspace to restore with a format-2 session, if it is a Screen 3 one. */
export function reopenableScreen3Workspace(
  remembered: string | null | undefined,
): Screen3WorkspaceId | null {
  return isScreen3Workspace(remembered) ? (remembered as Screen3WorkspaceId) : null;
}

export function isReopenableSession(session: SessionSummary | null | undefined): boolean {
  return (
    session != null &&
    session.state === "LOADED" &&
    !session.legacy_session_present &&
    session.session_id !== null &&
    session.head_version_id !== null &&
    (session.status === "ACTIVE" || session.status === "STALE_SOURCE")
  );
}

/** `GET /session` of the v2 API; any failure (network, legacy, none) means "no reopen". */
export async function probeFormat2Session(
  caseId: string,
  options: { baseUrl?: string; fetch?: FetchLike } = {},
): Promise<SessionSummary | null> {
  try {
    const session = await createScreen3Api({ caseId, ...options }).getSession();
    return isReopenableSession(session) ? session : null;
  } catch {
    return null;
  }
}
