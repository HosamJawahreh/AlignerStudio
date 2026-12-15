/**
 * Verify Teeth review state: loads the server review for the handoff on screen, saves doctor
 * decisions and the acceptance one request at a time, and drops any response that belongs to
 * other geometry (a new rebuild, segmentation or identity).
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { VerifyHandoff } from "./verifyHandoff";
import {
  decisionErrorText,
  reviewMatchesHandoff,
  type VerifyAcceptedState,
  type VerifyDecisionAction,
  type VerifyReview,
} from "./verifyReview";

export interface VerifyReviewApi {
  getVerifyReview(caseId: string): Promise<VerifyReview>;
  setVerifyToothDecision(
    caseId: string,
    toothInstanceId: string,
    decision: VerifyDecisionAction,
    fdi?: number | null,
  ): Promise<VerifyReview>;
  setVerifyMissingFdi?: (
    caseId: string,
    arch: "upper" | "lower",
    fdi: number,
    action: "set" | "clear",
    confirmToothInstanceIds?: string[],
  ) => Promise<VerifyReview>;
  acceptVerifyReview(caseId: string, reviewSha256: string): Promise<VerifyReview>;
  getAcceptedVerifyReview(caseId: string): Promise<VerifyAcceptedState>;
}

export interface UseVerifyReviewInput {
  api: VerifyReviewApi;
  caseId: string | null;
  /** Verify is open with a valid Rebuild → Verify handoff. */
  active: boolean;
  handoff: VerifyHandoff | null;
}

export interface VerifyReviewController {
  /** The review, only while it describes the handoff on screen. */
  review: VerifyReview | null;
  loading: boolean;
  saving: boolean;
  error: string | null;
  decide(toothInstanceId: string, decision: VerifyDecisionAction, fdi?: number | null): Promise<boolean>;
  setMissingFdi(
    arch: "upper" | "lower",
    fdi: number,
    action: "set" | "clear",
    confirmToothInstanceIds?: string[],
  ): Promise<boolean>;
  accept(): Promise<boolean>;
  /** Re-reads the accepted state from the server for the Screen 3 handoff. */
  acceptedState(): Promise<VerifyAcceptedState | null>;
}

const STALE_TEXT = "The rebuilt model changed. Return to Rebuild Scans.";

function errorCode(error: unknown): string | null {
  return error && typeof error === "object" && "code" in error && typeof error.code === "string"
    ? error.code
    : null;
}

export function verifyReviewKey(caseId: string | null, handoff: VerifyHandoff | null): string | null {
  if (!caseId || !handoff) return null;
  const arches = (["upper", "lower"] as const)
    .map((arch) => `${handoff.arches[arch].rebuiltMeshSha256}:${handoff.arches[arch].identityArtifactSha256}`)
    .join("|");
  return `${caseId}|${handoff.key}|${arches}`;
}

export function useVerifyReview({ api, caseId, active, handoff }: UseVerifyReviewInput): VerifyReviewController {
  const key = active ? verifyReviewKey(caseId, handoff) : null;
  const [loaded, setLoaded] = useState<{ key: string; review: VerifyReview } | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<{ key: string; text: string } | null>(null);
  const keyRef = useRef(key);
  keyRef.current = key;
  const savingRef = useRef(false);
  const handoffRef = useRef(handoff);
  handoffRef.current = handoff;

  const receive = useCallback((requestKey: string, review: VerifyReview): boolean => {
    if (keyRef.current !== requestKey) return false;
    if (!reviewMatchesHandoff(review, handoffRef.current)) {
      setLoaded(null);
      setError({ key: requestKey, text: STALE_TEXT });
      return false;
    }
    setLoaded({ key: requestKey, review });
    setError(null);
    return true;
  }, []);

  useEffect(() => {
    if (!key || !caseId) return;
    let cancelled = false;
    setLoading(true);
    api
      .getVerifyReview(caseId)
      .then((review) => {
        if (!cancelled) receive(key, review);
      })
      .catch(() => {
        if (!cancelled) setError({ key, text: "Tooth numbering could not be loaded. Try again." });
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [api, caseId, key, receive]);

  const review = loaded && loaded.key === key ? loaded.review : null;

  const run = useCallback(
    async (request: () => Promise<VerifyReview>): Promise<boolean> => {
      const requestKey = keyRef.current;
      if (!requestKey || savingRef.current) return false;
      savingRef.current = true;
      setSaving(true);
      try {
        return receive(requestKey, await request());
      } catch (failure) {
        if (keyRef.current === requestKey) setError({ key: requestKey, text: decisionErrorText(errorCode(failure)) });
        return false;
      } finally {
        savingRef.current = false;
        setSaving(false);
      }
    },
    [receive],
  );

  const decide = useCallback(
    (toothInstanceId: string, decision: VerifyDecisionAction, fdi: number | null = null) =>
      caseId ? run(() => api.setVerifyToothDecision(caseId, toothInstanceId, decision, fdi)) : Promise.resolve(false),
    [api, caseId, run],
  );

  const setMissingFdi = useCallback(
    (
      arch: "upper" | "lower",
      fdi: number,
      action: "set" | "clear",
      confirmToothInstanceIds?: string[],
    ) =>
      caseId && api.setVerifyMissingFdi
        ? run(() => api.setVerifyMissingFdi!(caseId, arch, fdi, action, confirmToothInstanceIds))
        : Promise.resolve(false),
    [api, caseId, run],
  );

  const accept = useCallback(() => {
    if (!caseId || !review || !review.gate.passed) return Promise.resolve(false);
    if (review.state === "accepted") return Promise.resolve(true);
    return run(() => api.acceptVerifyReview(caseId, review.review_sha256));
  }, [api, caseId, review, run]);

  const acceptedState = useCallback(async () => {
    if (!caseId || !review || review.state !== "accepted") return null;
    try {
      const state = await api.getAcceptedVerifyReview(caseId);
      return state.review_sha256 === review.review_sha256 ? state : null;
    } catch {
      return null;
    }
  }, [api, caseId, review]);

  return {
    review,
    loading: Boolean(key) && loading && !review,
    saving,
    error: error && error.key === key ? error.text : null,
    decide,
    setMissingFdi,
    accept,
    acceptedState,
  };
}
