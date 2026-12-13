/** Progress state for preparing a planning session from the current source-bound tooth identity. */

import { useCallback, useEffect, useRef, useState } from "react";
import type { CadOperationLoaderView } from "../workspace/CadOperationLoader";
import { openFailureMessage } from "./clinicalText";
import {
  preparePlan,
  type PreparePlanOptions,
  type PreparePlanResult,
  type PreparePlanStep,
} from "./preparePlan";

type StepState = "waiting" | "running" | "done";

export interface PlanPreparationState {
  phase: "idle" | "running" | "failed";
  steps: Record<PreparePlanStep, StepState>;
  code: string | null;
}

const STEP_TEXT: Record<PreparePlanStep, string> = {
  plan: "Stage 0 from the current tooth identity",
  teeth: "Teeth ready to move",
  gingiva: "Gingiva ready for planning",
};

const ORDER: readonly PreparePlanStep[] = ["plan", "teeth", "gingiva"];

export const IDLE_PLAN_PREPARATION: PlanPreparationState = {
  phase: "idle",
  steps: { plan: "waiting", teeth: "waiting", gingiva: "waiting" },
  code: null,
};

export function planPreparationView(state: PlanPreparationState): CadOperationLoaderView {
  const done = ORDER.filter((step) => state.steps[step] === "done").length;
  const current = ORDER.find((step) => state.steps[step] === "running") ?? null;
  const failed = state.phase === "failed";
  return {
    visible: state.phase !== "idle",
    title: failed ? "The treatment plan could not be generated" : "Generating treatment plan",
    headline: failed ? null : "Preparing the current case for Screen 3",
    statusLine: failed ? null : current ? `${STEP_TEXT[current]}…` : null,
    progress: failed ? null : done / ORDER.length,
    indeterminate: false,
    complete: false,
    failed,
    rows: ORDER.map((step) => ({
      id: step,
      state: failed && state.steps[step] === "running" ? "failed" : state.steps[step],
      text: STEP_TEXT[step],
    })),
    detail: failed ? openFailureMessage(state.code) : null,
    technicalDetail: null,
    canRetry: failed,
    stage: failed ? "failed" : (current ?? "running"),
  };
}

export interface PlanPreparation {
  state: PlanPreparationState;
  view: CadOperationLoaderView;
  start: (
    options: Omit<PreparePlanOptions, "onProgress">,
  ) => Promise<PreparePlanResult | { status: "cancelled" }>;
  fail: (code: string) => void;
  reset: () => void;
}

/** One preparation at a time; a newer start or `reset` makes older runs inert. */
export function usePlanPreparation(run: typeof preparePlan = preparePlan): PlanPreparation {
  const [state, setState] = useState<PlanPreparationState>(IDLE_PLAN_PREPARATION);
  const token = useRef(0);
  useEffect(
    () => () => {
      token.current += 1;
    },
    [],
  );

  const start = useCallback<PlanPreparation["start"]>(
    async (options) => {
      const mine = ++token.current;
      setState({ ...IDLE_PLAN_PREPARATION, phase: "running" });
      let result: PreparePlanResult;
      try {
        result = await run({
          ...options,
          onProgress: ({ step, state: stepState }) => {
            if (token.current !== mine) return;
            setState((current) => ({
              ...current,
              steps: { ...current.steps, [step]: stepState },
            }));
          },
        });
      } catch (error) {
        result = { status: "failed", code: error instanceof Error ? error.message : "failed" };
      }
      if (token.current !== mine) return { status: "cancelled" };
      if (result.status === "failed") {
        const code = result.code;
        setState((current) => ({ ...current, phase: "failed", code }));
      }
      return result;
    },
    [run],
  );

  const reset = useCallback(() => {
    token.current += 1;
    setState(IDLE_PLAN_PREPARATION);
  }, []);

  const fail = useCallback((code: string) => {
    token.current += 1;
    setState((current) => ({ ...current, phase: "failed", code }));
  }, []);

  return { state, view: planPreparationView(state), start, fail, reset };
}
