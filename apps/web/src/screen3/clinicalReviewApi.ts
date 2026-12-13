import { DEFAULT_API_BASE_URL } from "./api";
import type { ClinicalReviewSnapshot } from "./clinicalReview";

export interface ClinicalReviewApi {
  get(): Promise<ClinicalReviewSnapshot>;
  start(versionId: string): Promise<ClinicalReviewSnapshot>;
  markFindings(versionId: string, findingIds: string[]): Promise<ClinicalReviewSnapshot>;
  complete(versionId: string): Promise<ClinicalReviewSnapshot>;
}

export function createClinicalReviewApi(
  caseId: string,
  fetcher: typeof fetch = fetch,
  baseUrl = DEFAULT_API_BASE_URL,
): ClinicalReviewApi {
  const prefix = `${baseUrl.replace(/\/+$/, "")}/cases/${encodeURIComponent(caseId)}/treatment/v2/review`;
  async function request(path = "", body?: unknown): Promise<ClinicalReviewSnapshot> {
    const response = await fetcher(`${prefix}${path}`, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!response.ok) {
      const payload = (await response.json().catch(() => null)) as {
        detail?: { message?: string; code?: string };
      } | null;
      throw new Error(
        payload?.detail?.message || payload?.detail?.code || `http_${response.status}`,
      );
    }
    return (await response.json()) as ClinicalReviewSnapshot;
  }
  return {
    get: () => request(),
    start: (versionId) => request("/start", { expected_version_id: versionId }),
    markFindings: (versionId, findingIds) =>
      request("/findings", { expected_version_id: versionId, finding_ids: findingIds }),
    complete: (versionId) => request("/complete", { expected_version_id: versionId }),
  };
}
