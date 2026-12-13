/**
 * Verify Teeth — Tooth Numbering: per-arch numbering in arch order, the review state of every
 * tooth, and the one Accept action. Numbers come only from the server review (verified identity
 * or a doctor decision); proposals are shown as proposals.
 */

import type { VerifyReview, VerifyReviewTooth } from "./verifyReview";
import {
  acceptBlockerText,
  archNumbering,
  suggestedMissingPositions,
  verifyToothLabel,
} from "./verifyReview";
import type { PipelineDiagnostic } from "../api/client";
import { useState } from "react";
import { archFdiPositions } from "./verifyReview";
import type { ReconArch } from "./autoReconstruction";

export interface ToothNumberingPanelProps {
  review: VerifyReview | null;
  selectedKey?: string | null;
  busy?: boolean;
  /** Doctor-facing limitation already stored with the segmentation result. */
  limitation?: string | null;
  segmentationByArch?: PipelineDiagnostic["segmentation_by_arch"];
  /** Hide number grids/details in presentation modes that do not need doctor numbering UI. */
  showDetails?: boolean;
  absentFdi?: Partial<Record<ReconArch, number[]>>;
  onSetMissingFdi?: (arch: ReconArch, fdi: number, action: "set" | "clear") => void;
  onSelect?: (toothInstanceId: string) => void;
  onInspect?: (toothInstanceId: string) => void;
  onAccept?: () => void;
}

function cellClass(tooth: VerifyReviewTooth, selected: boolean): string {
  return ["cad-tooth-numbering-cell", `is-${verifyToothLabel(tooth).state}`, selected ? "is-selected" : ""]
    .filter(Boolean)
    .join(" ");
}

function acceptedAt(review: VerifyReview): string | null {
  const at = review.acceptance?.accepted_at;
  if (!at) return null;
  const date = new Date(at);
  return Number.isNaN(date.getTime())
    ? null
    : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function ToothNumberingPanel({
  review,
  selectedKey = null,
  busy = false,
  limitation = null,
  showDetails = true,
  absentFdi,
  onSetMissingFdi,
  onSelect,
  onAccept,
}: ToothNumberingPanelProps): JSX.Element {
  const accepted = review?.state === "accepted";
  const blocker = acceptBlockerText(review);
  const arches = review && review.state !== "unavailable" ? archNumbering(review) : [];
  const time = review && accepted ? acceptedAt(review) : null;
  const missingTeeth = review?.teeth.filter((tooth) => tooth.status === "missing") ?? [];
  const [missingPosition, setMissingPosition] = useState<Partial<Record<ReconArch, number>>>({});
  return (
    <div
      className={`cad-tooth-numbering${accepted ? " is-accepted" : ""}`}
      data-testid="tooth-numbering-panel"
      data-accepted={accepted ? "true" : "false"}
    >
      <header className="cad-tooth-numbering-head">
        <strong>{showDetails ? "Tooth Numbering" : "Verify Teeth"}</strong>
        <button
          type="button"
          className="cad-tooth-numbering-accept"
          data-testid="tooth-numbering-accept"
          disabled={busy || accepted || blocker !== null}
          title={blocker ?? undefined}
          onClick={() => onAccept?.()}
        >
          {accepted ? "Accepted" : "Accept"}
        </button>
      </header>
      {showDetails ? arches.map((row) => (
        <div key={row.arch} className="cad-tooth-numbering-arch" data-arch={row.arch}>
          <span className="cad-tooth-numbering-arch-label" data-testid={`tooth-numbering-count-${row.arch}`}>
            {row.label} <b>{row.numbered}/{row.total}</b>
          </span>
          <div className="cad-tooth-numbering-cells">
            {row.teeth.map((tooth) => {
              const label = verifyToothLabel(tooth);
              return (
                <button
                  key={tooth.tooth_instance_id}
                  type="button"
                  className={cellClass(tooth, selectedKey === tooth.tooth_instance_id)}
                  data-testid={`tooth-numbering-cell-${tooth.tooth_instance_id}`}
                  data-status={tooth.status}
                  aria-pressed={selectedKey === tooth.tooth_instance_id}
                  onClick={() => onSelect?.(tooth.tooth_instance_id)}
                >
                  {label.text}
                </button>
              );
            })}
          </div>
        </div>
      )) : null}
      {showDetails && onSetMissingFdi ? (
        <div className="cad-tooth-numbering-missing-control" data-testid="missing-fdi-control">
          {review ? (['upper', 'lower'] as const).flatMap((arch) =>
            suggestedMissingPositions(review, arch)
              .filter((fdi) => !(absentFdi?.[arch] ?? []).includes(fdi))
              .map((fdi) => (
                <div key={`${arch}-${fdi}`} className="cad-tooth-numbering-gap" data-testid={`possible-missing-${fdi}`}>
                  <span>Possible missing tooth: FDI {fdi}. Neighboring identities leave this position open.</span>
                  <button type="button" onClick={() => onSetMissingFdi(arch, fdi, "set")}>
                    Confirm FDI {fdi} missing
                  </button>
                </div>
              )),
          ) : null}
          {review && (['upper', 'lower'] as const).some((arch) => suggestedMissingPositions(review, arch).length > 0) ? (
            <small className="cad-tooth-numbering-gap-note">A numbering gap is a prompt for review, not an automatic diagnosis. Confirming it does not renumber neighboring teeth.</small>
          ) : null}
          {(["upper", "lower"] as const).map((arch) => {
            const absent = new Set(absentFdi?.[arch] ?? []);
            const assigned = new Set(
              (review?.teeth ?? [])
                .filter((tooth) => tooth.arch === arch && tooth.status !== "missing")
                .map((tooth) => tooth.fdi)
                .filter((fdi): fdi is number => fdi !== null),
            );
            const options = archFdiPositions(arch).filter((fdi) => !assigned.has(fdi));
            const suggestions = review ? suggestedMissingPositions(review, arch) : [];
            const selected = missingPosition[arch] ?? suggestions.find((fdi) => !absent.has(fdi)) ?? options.find((fdi) => !absent.has(fdi)) ?? options[0];
            return (
              <div key={arch} className="cad-tooth-numbering-missing-row">
                <span>{arch === "upper" ? "Upper" : "Lower"}</span>
                <select
                  aria-label={`${arch} missing FDI position`}
                  value={selected ?? ""}
                  onChange={(event) => setMissingPosition((current) => ({
                    ...current,
                    [arch]: Number(event.target.value),
                  }))}
                >
                  {options.map((fdi) => (
                    <option key={fdi} value={fdi}>
                      FDI {fdi}{absent.has(fdi) ? " - missing" : suggestions.includes(fdi) ? " - possible gap" : ""}
                    </option>
                  ))}
                </select>
                {selected !== undefined ? (
                  <button
                    type="button"
                    onClick={() => onSetMissingFdi(arch, selected, absent.has(selected) ? "clear" : "set")}
                  >
                    {absent.has(selected) ? "Clear missing" : "Mark missing"}
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}
      {showDetails && missingTeeth.length > 0 ? (
        <p className="cad-tooth-numbering-missing" data-testid="tooth-numbering-missing">
          Missing teeth marked by doctor: {missingTeeth.length}
        </p>
      ) : null}
      {showDetails ? <p
        className={`cad-tooth-numbering-note${accepted ? " is-accepted" : blocker ? " is-blocked" : ""}`}
        data-testid="tooth-numbering-note"
        role="status"
      >
        {accepted
          ? `Accepted by doctor${time ? ` at ${time}` : ""}; clinical validation not established. Next continues to treatment setup.`
          : blocker ?? "All teeth reviewed. Accept to confirm the numbering (clinical validation not established)."}
        {limitation ? ` ${limitation}` : ""}
      </p> : null}
    </div>
  );
}
