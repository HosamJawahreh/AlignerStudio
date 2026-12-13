/**
 * V1.1 UX-2 Presentation Layer — PRESENTATION_ONLY visuals.
 *
 * Never overwrite TreatmentSession / segmentation / FDI / validation truth.
 * Never persist presentation labels as clinical FDI.
 * Technical Mode may expose raw toothRef; Doctor Mode must not.
 */

import { toothReviewLabel, type ToothIdentityInput, type ToothReviewLabel } from "../interaction/model";

export const PRESENTATION_LAYER_KIND = "PRESENTATION_ONLY" as const;

export type PresentationNumberingScheme = "authoritative_fdi" | "positional" | "unresolved";

export interface PresentationToothLabel {
  /** Stable domain key — selection identity. */
  toothRef: string;
  arch: "upper" | "lower" | null;
  /** Doctor-facing short label (never raw instance id in Doctor Mode). */
  doctorLabel: string;
  /** Raw engineering identity — Technical Mode only. */
  technicalLabel: string;
  numberingScheme: PresentationNumberingScheme;
  unresolved: boolean;
  fdiAuthoritative: boolean;
  presentationOnly: true;
  identityTruth: ToothReviewLabel["identityTruth"];
  fixture: boolean;
  /** 1-based positional index within arch for presentation ordering. */
  positionalIndex: number | null;
}

export interface PresentationMapSlot {
  tooth: PresentationToothLabel;
  selected: boolean;
  hovered: boolean;
  hidden: boolean;
}

/**
 * Sort teeth into a stable left→right presentation order per arch.
 * Uses instanceId ascending as a deterministic stand-in for anatomical order
 * when clinical chart positions are unavailable — presentation-only.
 */
export function sortForPresentationArch(
  teeth: readonly ToothIdentityInput[],
  arch: "upper" | "lower",
): ToothIdentityInput[] {
  return teeth
    .filter((tooth) => tooth.arch === arch)
    .slice()
    .sort((left, right) => {
      const a = typeof left.instanceId === "number" ? left.instanceId : 0;
      const b = typeof right.instanceId === "number" ? right.instanceId : 0;
      return a - b;
    });
}

/** Build presentation labels — never invents clinical FDI. */
export function buildPresentationToothLabels(
  teeth: readonly ToothIdentityInput[],
): PresentationToothLabel[] {
  const upper = sortForPresentationArch(teeth, "upper");
  const lower = sortForPresentationArch(teeth, "lower");
  const other = teeth.filter((tooth) => tooth.arch !== "upper" && tooth.arch !== "lower");

  const labeled: PresentationToothLabel[] = [];
  const pushArch = (list: ToothIdentityInput[], arch: "upper" | "lower" | null) => {
    list.forEach((tooth, index) => {
      const review = toothReviewLabel(tooth);
      const positionalIndex = arch ? index + 1 : null;
      let numberingScheme: PresentationNumberingScheme = "unresolved";
      let doctorLabel = review.text;
      if (review.fdiAuthoritative) {
        numberingScheme = "authoritative_fdi";
        doctorLabel = String(tooth.fdiNumber);
      } else if (review.doctorAuthored && !review.unresolved) {
        numberingScheme = "authoritative_fdi";
        doctorLabel = review.text.replace(/^FDI\s+/i, "");
      } else if (positionalIndex != null) {
        numberingScheme = "positional";
        // Presentation index only — never imply FDI. Prefer "7" over "07".
        doctorLabel = String(positionalIndex);
      } else {
        doctorLabel = "—";
      }
      labeled.push({
        toothRef: review.toothRef,
        arch: review.arch,
        doctorLabel,
        technicalLabel: review.toothRef,
        numberingScheme,
        unresolved: review.unresolved,
        fdiAuthoritative: review.fdiAuthoritative,
        presentationOnly: true,
        identityTruth: review.identityTruth,
        fixture: review.fixture,
        positionalIndex,
      });
    });
  };

  pushArch(upper, "upper");
  pushArch(lower, "lower");
  pushArch(other, null);
  return labeled;
}

/** Compact map cell label — arch row already provides Upper/Lower context. */
export function dentalMapCellLabel(label: PresentationToothLabel): string {
  if (label.numberingScheme === "authoritative_fdi") return label.doctorLabel;
  return label.doctorLabel;
}

/** Doctor Mode 3D / chip label — never raw toothRef, never implied FDI. */
export function doctorModeToothLabel(label: PresentationToothLabel): string {
  if (presentationLabelIsClinicalFdi(label) || label.numberingScheme === "authoritative_fdi") {
    return label.doctorLabel;
  }
  // Local instance identity only — never invent FDI or "Upper N" engineering labels.
  const ordinal = Number.parseInt(String(label.doctorLabel).replace(/\D+/g, ""), 10);
  if (Number.isFinite(ordinal) && ordinal > 0) return `Tooth ${ordinal}`;
  return "Tooth";
}

/** Guard: presentation labels must never be treated as clinical FDI numbers. */
export function presentationLabelIsClinicalFdi(label: PresentationToothLabel): boolean {
  return label.fdiAuthoritative && label.numberingScheme === "authoritative_fdi";
}

export function clinicalPayloadRejectsPresentationGeometry(payload: object): boolean {
  const text = JSON.stringify(payload);
  return !text.includes('"presentationOnly":true') && !text.includes(PRESENTATION_LAYER_KIND);
}
