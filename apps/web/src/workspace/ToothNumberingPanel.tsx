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
import { ConfirmDialog } from "../design-system";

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
  onSetMissingFdi?: (
    arch: ReconArch,
    fdi: number,
    action: "set" | "clear",
    confirmToothInstanceIds?: string[],
  ) => Promise<boolean> | void;
  confirmationError?: string | null;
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
  confirmationError = null,
  onSelect,
  onAccept,
}: ToothNumberingPanelProps): JSX.Element {
  const accepted = review?.state === "accepted";
  const blocker = acceptBlockerText(review);
  const arches = review && review.state !== "unavailable" ? archNumbering(review) : [];
  const time = review && accepted ? acceptedAt(review) : null;
  const missingTeeth = review?.teeth.filter((tooth) => tooth.status === "missing") ?? [];
  const countConflicts = review?.checks?.find(
    (check) => check.id === "confirmed_absence_consistency",
  )?.review_required?.filter(
    (finding) => finding.code === "tooth_count_exceeds_available_fdi_positions",
  ) ?? [];
  const [missingPosition, setMissingPosition] = useState<Partial<Record<ReconArch, number>>>({});
  const [missing35Dismissed, setMissing35Dismissed] = useState(false);
  const [manualMissing35Prompt, setManualMissing35Prompt] = useState(false);
  const [confirmingMissing35, setConfirmingMissing35] = useState(false);
  const [missing35Error, setMissing35Error] = useState<string | null>(null);
  const missing35Proposals = (review?.teeth ?? []).filter(
    (tooth) =>
      tooth.arch === "lower" &&
      tooth.status === "requires_review" &&
      tooth.model_proposed.identity_state === "requires_review" &&
      tooth.proposed_fdi !== null &&
      [46, 47, 48].includes(tooth.proposed_fdi),
  );
  const canConfirmPosteriorProposals =
    new Set(missing35Proposals.map((tooth) => tooth.proposed_fdi)).size === 3 &&
    missing35Proposals.length === 3;
  const missing35PromptOpen =
    showDetails &&
    Boolean(onSetMissingFdi) &&
    !missing35Dismissed &&
    !(absentFdi?.lower ?? []).includes(35) &&
    review !== null &&
    ((review.state === "open" && suggestedMissingPositions(review, "lower").includes(35)) ||
      manualMissing35Prompt);

  const confirmMissing35 = async () => {
    if (!onSetMissingFdi || confirmingMissing35) return;
    setConfirmingMissing35(true);
    setMissing35Error(null);
    try {
      const saved = await onSetMissingFdi(
        "lower",
        35,
        "set",
        canConfirmPosteriorProposals
          ? missing35Proposals.map((tooth) => tooth.tooth_instance_id)
          : undefined,
      );
      if (saved === false) {
        setMissing35Error("The confirmation was not saved. Review the error and try again.");
      } else {
        setMissing35Dismissed(true);
        setManualMissing35Prompt(false);
      }
    } catch {
      setMissing35Error("The confirmation could not be saved. Check the connection and try again.");
    } finally {
      setConfirmingMissing35(false);
    }
  };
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
              .filter((fdi) => !(arch === "lower" && fdi === 35))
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
            <small className="cad-tooth-numbering-gap-note">A numbering gap is a prompt for the doctor, not an automatic diagnosis. The FDI 35 prompt confirms 46–48 only when all three current proposals are available.</small>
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
                    onClick={() => {
                      if (arch === "lower" && selected === 35 && !absent.has(selected)) {
                        setMissing35Dismissed(false);
                        setManualMissing35Prompt(true);
                      } else {
                        onSetMissingFdi(arch, selected, absent.has(selected) ? "clear" : "set");
                      }
                    }}
                  >
                    {absent.has(selected) ? "Clear missing" : "Mark missing"}
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}
      <ConfirmDialog
        open={missing35PromptOpen}
        title="Confirm lower FDI 35"
        message={
          canConfirmPosteriorProposals
            ? "Is FDI 35 missing from the lower arch? Yes records 35 as missing and confirms the current proposed labels 46, 47, and 48. No leaves the review unchanged."
            : "Is FDI 35 missing from the lower arch? Yes records 35 as missing. The current review does not contain all three proposed labels 46, 47, and 48, so those identities will remain unresolved."
        }
        confirmLabel="Yes"
        cancelLabel="No"
        busy={confirmingMissing35 || busy}
        errorMessage={confirmationError ?? missing35Error}
        onConfirm={() => void confirmMissing35()}
        onCancel={() => setMissing35Dismissed(true)}
      />
      {showDetails && missingTeeth.length > 0 ? (
        <p className="cad-tooth-numbering-missing" data-testid="tooth-numbering-missing">
          Missing teeth marked by doctor: {missingTeeth.length}
        </p>
      ) : null}
      {showDetails && countConflicts.map((finding) => (
        <p key={String(finding.arch)} className="cad-tooth-numbering-note is-blocked" role="alert">
          {`${finding.arch === "lower" ? "Lower" : "Upper"} arch needs segmentation review: ${finding.segmented_instances} tooth segments for ${finding.available_positions} available FDI positions after confirmed absences. Check for an extra segment or an identity error.`}
        </p>
      ))}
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
