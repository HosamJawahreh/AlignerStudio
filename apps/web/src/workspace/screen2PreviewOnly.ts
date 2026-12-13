const PREVIEW_ONLY_CASE_KEY = "alignerstudio.screen2.preview-only-case";

type KeyValueStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export function readScreen2PreviewOnlyCase(storage: KeyValueStorage | null): string | null {
  try {
    const value = storage?.getItem(PREVIEW_ONLY_CASE_KEY)?.trim();
    return value || null;
  } catch {
    return null;
  }
}

export function setScreen2PreviewOnlyCase(
  storage: KeyValueStorage | null,
  caseId: string,
): void {
  try {
    storage?.setItem(PREVIEW_ONLY_CASE_KEY, caseId);
  } catch {
    // The in-memory preview guard remains active when browser storage is unavailable.
  }
}

export function clearScreen2PreviewOnlyCase(
  storage: KeyValueStorage | null,
  caseId: string | null,
): void {
  if (!caseId || readScreen2PreviewOnlyCase(storage) !== caseId) return;
  try {
    storage?.removeItem(PREVIEW_ONLY_CASE_KEY);
  } catch {
    // A later saved-case open will set the marker again.
  }
}
