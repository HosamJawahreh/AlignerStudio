/**
 * UX-3 / UX-4 — Compact CAD tooth table (selection tool, not a spreadsheet).
 * Verify mode: TOOTH · ARCH · IDENTITY · STATUS (not Move/Rot setup UI).
 */

import type { MovementSummary, ReviewToothMesh } from "../review/types";
import {
  doctorModeToothLabel,
  presentationLabelIsClinicalFdi,
  type PresentationToothLabel,
} from "./presentationLayer";
import { rotationMagnitude, translationMagnitude } from "./stagingPresentation";
import type { BoundaryReviewTooth } from "../api/client";
import { BOUNDARY_STATUS_LABEL, boundaryReviewKey, boundaryToothIdentity } from "./boundaryReview";

export interface ToothApplianceIndicator {
  toothRef: string;
  ipr: number;
  attachment: number;
  auxiliary: number;
}

export type ToothCadTableVariant = "setup" | "verify" | "boundary";

export interface ToothCadTableProps {
  labels: readonly PresentationToothLabel[];
  teeth: readonly ReviewToothMesh[];
  selectedKeys: readonly string[];
  hoveredKey: string | null;
  experienceMode: "doctor" | "technical";
  /** Verify Teeth uses identity columns; setup keeps Move/Rot. */
  variant?: ToothCadTableVariant;
  /** UX-4: show stage delta columns from rate / accumulated. */
  stagingMetrics?: boolean;
  stageIndex?: number;
  /** UX-5: compact appliance counts when records exist. */
  applianceIndicators?: readonly ToothApplianceIndicator[];
  onApplianceIndicator?: (toothRef: string, kind: "ipr" | "attachment" | "auxiliary") => void;
  /** Adjust Boundaries: review entries keyed "arch:archInstanceId". */
  boundaryReviewByKey?: ReadonlyMap<string, BoundaryReviewTooth>;
  onSelect: (toothRef: string, additive: boolean) => void;
  onHover: (toothRef: string | null) => void;
}

function movementMagnitude(m: MovementSummary | null | undefined): number {
  return translationMagnitude(m);
}

function verifyIdentity(entry: PresentationToothLabel): string {
  if (presentationLabelIsClinicalFdi(entry)) return entry.doctorLabel;
  if (entry.numberingScheme === "authoritative_fdi" && !entry.unresolved) return entry.doctorLabel;
  return "—";
}

function verifyStatus(entry: PresentationToothLabel, tooth: ReviewToothMesh | undefined): string {
  if (entry.unresolved || entry.numberingScheme === "unresolved") return "Pending";
  if (tooth?.validationStatus === "error" || tooth?.validationStatus === "warning") return "Review";
  if (presentationLabelIsClinicalFdi(entry) || entry.numberingScheme === "authoritative_fdi") {
    return "Verified";
  }
  return "Review";
}

function archLabel(arch: PresentationToothLabel["arch"]): string {
  if (arch === "upper") return "Upper";
  if (arch === "lower") return "Lower";
  return "—";
}

export function ToothCadTable({
  labels,
  teeth,
  selectedKeys,
  hoveredKey,
  experienceMode,
  variant = "setup",
  stagingMetrics = false,
  stageIndex,
  applianceIndicators = [],
  onApplianceIndicator,
  boundaryReviewByKey,
  onSelect,
  onHover,
}: ToothCadTableProps): JSX.Element {
  const byRef = new Map(teeth.map((t) => [t.toothRef ?? `instance:${t.instanceId}`, t]));
  const indicators = new Map(applianceIndicators.map((item) => [item.toothRef, item]));
  const showAppliances = applianceIndicators.some(
    (item) => item.ipr > 0 || item.attachment > 0 || item.auxiliary > 0,
  );
  const isVerify = variant === "verify";
  const isBoundary = variant === "boundary";

  return (
    <div
      className={[
        "tooth-cad-table",
        isVerify ? "is-verify" : "",
        isBoundary ? "is-boundary" : "",
        stagingMetrics ? "is-staging" : "",
        showAppliances ? "is-appliances" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      data-testid="tooth-cad-table"
      data-table-variant={variant}
      data-staging-metrics={stagingMetrics ? "true" : "false"}
      data-appliance-indicators={showAppliances ? "true" : "false"}
      onMouseLeave={() => onHover(null)}
    >
      <div className="tooth-cad-table-head">
        {isBoundary ? (
          <>
            <span>Tooth</span>
            <span>Boundary</span>
          </>
        ) : isVerify ? (
          <>
            <span>Tooth</span>
            <span>Arch</span>
            <span>Identity</span>
            <span>Status</span>
          </>
        ) : (
          <>
            <span>Tooth</span>
            {stagingMetrics ? <span>Stage</span> : null}
            <span>{stagingMetrics ? "Δ move" : "Move"}</span>
            <span>{stagingMetrics ? "Δ rot" : "Rot"}</span>
            <span>Status</span>
            {showAppliances ? <span>App</span> : null}
          </>
        )}
      </div>
      <div className="tooth-cad-table-body" role="listbox" aria-label="Tooth table" aria-multiselectable="true">
        {labels.map((entry) => {
          const tooth = byRef.get(entry.toothRef);
          const selected = selectedKeys.includes(entry.toothRef);
          const hovered = hoveredKey === entry.toothRef;
          const display =
            experienceMode === "technical" ? entry.technicalLabel : doctorModeToothLabel(entry);

          if (isBoundary) {
            const identity = boundaryToothIdentity(tooth);
            const review = identity ? boundaryReviewByKey?.get(boundaryReviewKey(identity)) : undefined;
            const status = review ? BOUNDARY_STATUS_LABEL[review.status] : "…";
            return (
              <button
                key={entry.toothRef}
                type="button"
                role="option"
                aria-selected={selected}
                className={[
                  "tooth-cad-table-row",
                  selected ? "is-selected" : "",
                  hovered ? "is-hovered" : "",
                  review ? `is-boundary-${review.status.toLowerCase()}` : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-testid={`tooth-table-${entry.toothRef}`}
                data-boundary-status={review?.status ?? "PENDING"}
                title={review?.messages.join(" ") || undefined}
                onMouseEnter={() => onHover(entry.toothRef)}
                onClick={(event) => onSelect(entry.toothRef, event.shiftKey || event.metaKey || event.ctrlKey)}
              >
                <strong>{review?.label ?? display}</strong>
                <span data-testid={`tooth-boundary-${entry.toothRef}`}>{status}</span>
              </button>
            );
          }

          if (isVerify) {
            const identity = verifyIdentity(entry);
            const status = verifyStatus(entry, tooth);
            return (
              <button
                key={entry.toothRef}
                type="button"
                role="option"
                aria-selected={selected}
                className={[
                  "tooth-cad-table-row",
                  selected ? "is-selected" : "",
                  hovered ? "is-hovered" : "",
                  status === "Pending" ? "is-unresolved" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-testid={`tooth-table-${entry.toothRef}`}
                data-verify-status={status}
                onMouseEnter={() => onHover(entry.toothRef)}
                onClick={(event) => onSelect(entry.toothRef, event.shiftKey || event.metaKey || event.ctrlKey)}
              >
                <strong>{display}</strong>
                <span>{archLabel(entry.arch)}</span>
                <span data-testid={`tooth-identity-${entry.toothRef}`}>{identity}</span>
                <span data-testid={`tooth-status-${entry.toothRef}`}>{status}</span>
              </button>
            );
          }

          const move = stagingMetrics
            ? movementMagnitude(tooth?.rate)
            : movementMagnitude(tooth?.movement);
          const rot = stagingMetrics
            ? rotationMagnitude(tooth?.rate)
            : rotationMagnitude(tooth?.movement);
          const status = tooth?.movement?.locked
            ? "Locked"
            : tooth?.movement?.excluded
              ? "Excluded"
              : tooth?.validationStatus === "error" || tooth?.validationStatus === "warning"
                ? "Review"
                : move > 0.01 || rot > 0.01
                  ? stagingMetrics
                    ? "Active"
                    : "Moved"
                  : "—";
          const counts = indicators.get(entry.toothRef);
          return (
            <button
              key={entry.toothRef}
              type="button"
              role="option"
              aria-selected={selected}
              className={[
                "tooth-cad-table-row",
                selected ? "is-selected" : "",
                hovered ? "is-hovered" : "",
                stagingMetrics && move > 0.01 ? "is-active-stage" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              data-testid={`tooth-table-${entry.toothRef}`}
              onMouseEnter={() => onHover(entry.toothRef)}
              onClick={(event) => onSelect(entry.toothRef, event.shiftKey || event.metaKey || event.ctrlKey)}
            >
              <strong>{display}</strong>
              {stagingMetrics ? <span>{stageIndex ?? "—"}</span> : null}
              <span>{move.toFixed(2)}</span>
              <span>{rot.toFixed(1)}°</span>
              <span>{status}</span>
              {showAppliances ? (
                <span className="tooth-appliance-indicators" data-testid={`tooth-app-${entry.toothRef}`}>
                  {counts && counts.ipr > 0 ? (
                    <em
                      data-testid={`tooth-ipr-${entry.toothRef}`}
                      title={`${counts.ipr} IPR`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onApplianceIndicator?.(entry.toothRef, "ipr");
                      }}
                    >
                      I{counts.ipr}
                    </em>
                  ) : null}
                  {counts && counts.attachment > 0 ? (
                    <em
                      data-testid={`tooth-att-${entry.toothRef}`}
                      title={`${counts.attachment} attachment`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onApplianceIndicator?.(entry.toothRef, "attachment");
                      }}
                    >
                      A{counts.attachment}
                    </em>
                  ) : null}
                  {counts && counts.auxiliary > 0 ? (
                    <em
                      data-testid={`tooth-aux-${entry.toothRef}`}
                      title={`${counts.auxiliary} auxiliary`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onApplianceIndicator?.(entry.toothRef, "auxiliary");
                      }}
                    >
                      X{counts.auxiliary}
                    </em>
                  ) : null}
                  {!counts || (counts.ipr === 0 && counts.attachment === 0 && counts.auxiliary === 0)
                    ? "—"
                    : null}
                </span>
              ) : null}
            </button>
          );
        })}
      </div>
    </div>
  );
}
