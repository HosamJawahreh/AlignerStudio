/**
 * UX-10 — Single Doctor Mode terminology dictionary.
 * Never expose backend enum names on the primary clinical surface.
 */

export const DOCTOR_WORKFLOW_LABELS = {
  "case-intake": "Case",
  analysis: "Segment",
  "treatment-setup": "Setup",
  staging: "Staging",
  refinement: "Finish",
  validation: "Validate",
  production: "Produce",
} as const;

const TITLE_REPLACEMENTS: readonly [RegExp, string][] = [
  [/\bREQUIRES_REVIEW\b/gi, "Needs review"],
  [/\bNOT_AVAILABLE\b/gi, "Unavailable for this case"],
  [/\bSTALE\b/gi, "Needs recompute"],
  [/\bINVALID\b/gi, "Blocked"],
  [/\bMODEL_PREDICTION\b/gi, "Segmentation"],
  [/\bSEGMENTATION_DERIVED_REFINEMENT\b/gi, "Refined segmentation"],
  [/\bDERIVED_GEOMETRY\b/gi, "Prepared model"],
  [/\bPRESENTATION_ONLY\b/gi, "Chart label"],
  [/\bGEOMETRIC[_ ]CONTACT\b/gi, "Contact"],
  [/\bGEOMETRIC[_ ]OVERLAP\b/gi, "Overlap"],
  [/\bDOCTOR_AUTHORED\b/gi, "Doctor-authored"],
  [/\bDOCTOR_ACCEPTED\b/gi, "Accepted"],
  [/\bDOCTOR_ADJUSTED\b/gi, "Doctor-adjusted"],
  [/\bCROWN_COMPUTED\b/gi, "Crown axis"],
  [/\bCOMPUTED\b/gi, "Ready"],
  [/\bOBSERVED_SEGMENTED\b/gi, "Segmented"],
  [/\bOBSERVED\b/gi, "Observed"],
  [/\bSEGMENTED\b/gi, "Segmented"],
  [/\bREADY_FOR_DOCTOR_REVIEW\b/gi, "Review ready"],
  [/\bREADY_FOR_MANUFACTURING_REVIEW\b/gi, "Ready for manufacturing review"],
  [/\bAPPROVED_FOR_PRODUCTION_REVIEW\b/gi, "Approved for production review"],
  [/\bNEEDS_CHANGES\b/gi, "Needs changes"],
  [/\bBLOCKED_BY_ENVIRONMENT\b/gi, "Blocked by environment"],
  [/\bgeometry_delta\b/gi, "geometry change"],
  [/\binstance[_ ]?id\b/gi, "tooth"],
  [/\bTreatmentSession\b/g, "case"],
  [/\bReviewBundle\b/g, "review"],
  [/\bFV-?\d+\b/gi, ""],
  [/\bUX-?\d+[A-Z]?\b/gi, ""],
];

const EMPTY_STATE: Record<string, string> = {
  no_tooth: "Select a tooth to continue.",
  no_instances: "No reviewed teeth are available for this arch yet.",
  occlusion:
    "A second reviewed arch and bite reference are required.",
  segmentation_unavailable: "Segmentation is unavailable for this case.",
  requires_segmentation: "Review segmentation before opening Setup.",
  requires_setup: "Create a treatment setup before opening this step.",
};

/** Doctor-facing label for any backend / enum string. */
export function doctorizeLabel(raw: string | null | undefined): string {
  if (!raw) return "Needs review";
  let text = String(raw).trim();
  for (const [pattern, replacement] of TITLE_REPLACEMENTS) {
    text = text.replace(pattern, replacement);
  }
  text = text.replaceAll("_", " ");
  text = text.replace(/\s+/g, " ").trim();
  return text || "Needs review";
}

/** Compact status chip labels used across desks. */
export function doctorStatusLabel(raw: string | null | undefined): string {
  const key = String(raw ?? "").toUpperCase();
  if (!key) return "Needs review";
  if (key.includes("STALE")) return "Needs recompute";
  if (key.includes("BLOCK") || key.includes("INVALID") || key.includes("MISMATCH")) {
    return "Blocked";
  }
  if (key.includes("NOT_AVAILABLE") || key.includes("UNAVAILABLE")) {
    return "Unavailable";
  }
  if (key.includes("REQUIRES_REVIEW") || key === "NEEDS_CHANGES") return "Needs review";
  if (key.includes("READY") || key.includes("COMPUTED") || key.includes("MATCH")) {
    return "Ready";
  }
  if (key.includes("DERIVED")) return "Prepared";
  return doctorizeLabel(raw);
}

export function doctorEmptyState(
  key: keyof typeof EMPTY_STATE,
  detail?: string | null,
): { title: string; detail: string } {
  if (key === "occlusion") {
    return { title: "Occlusion", detail: detail?.trim() || EMPTY_STATE.occlusion };
  }
  if (key === "no_tooth") {
    return { title: "Tooth", detail: detail?.trim() || EMPTY_STATE.no_tooth };
  }
  if (key === "no_instances") {
    return { title: "Teeth", detail: detail?.trim() || EMPTY_STATE.no_instances };
  }
  if (key === "segmentation_unavailable") {
    return {
      title: "Segmentation",
      detail: detail?.trim() || EMPTY_STATE.segmentation_unavailable,
    };
  }
  if (key === "requires_segmentation") {
    return { title: "Setup", detail: detail?.trim() || EMPTY_STATE.requires_segmentation };
  }
  return { title: "Locked", detail: detail?.trim() || EMPTY_STATE.requires_setup };
}

/** Progress titles — no raw job IDs. */
export function doctorProgressTitle(stageId: string | null | undefined): string {
  const key = String(stageId ?? "").toUpperCase();
  if (key.includes("SCAN") || key.includes("PREP")) return "Preparing scan";
  if (key.includes("SEGMENT")) return "Reviewing segmentation";
  if (key.includes("SETUP") || key.includes("PLAN")) return "Building treatment setup";
  if (key.includes("STAG")) return "Updating stages";
  if (key.includes("VALID")) return "Checking validation";
  if (key.includes("EXPORT") || key.includes("PROD") || key.includes("MANUF")) {
    return "Preparing production";
  }
  if (key.includes("REBUILD") || key.includes("RECON")) return "Updating dental model";
  return doctorizeLabel(stageId) || "Working";
}

/** Strip engineering tooth identity from doctor labels. */
export function doctorToothIdentity(raw: string | null | undefined): string {
  if (!raw) return "Tooth";
  const text = String(raw).trim();
  if (/instance:\d+/i.test(text) || /:instance:/i.test(text)) {
    const match = text.match(/instance:(\d+)/i);
    return match ? `Tooth ${Number(match[1]) + 1}` : "Tooth";
  }
  return doctorizeLabel(text);
}
