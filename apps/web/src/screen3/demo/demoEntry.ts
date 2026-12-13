/** Explicit entry for the isolated Keep-All demo. It is not a clinical case open. */

export const DEMO_WORKSPACE_CASE_ID = "8b121e5a-1e0e-494a-a4b2-f80982dcd636";
export const REAL_CASE_SCAN_ID = "7d3549cd_20261123185652";
export const DEMO_WORKSPACE_HASH = "#demo-workspace";

export function isDemoWorkspaceHash(hash: string): boolean {
  return demoWorkspaceCaseId(hash) !== null;
}

/** Keep-All demo, or `#demo-scan/<case-id>` for that case's own original scans. */
export function demoWorkspaceCaseId(hash: string): string | null {
  if (hash === DEMO_WORKSPACE_HASH) return DEMO_WORKSPACE_CASE_ID;
  const prefix = "#demo-scan/";
  if (!hash.startsWith(prefix)) return null;
  const caseId = hash.slice(prefix.length);
  return caseId === REAL_CASE_SCAN_ID || /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(caseId)
    ? caseId
    : null;
}
