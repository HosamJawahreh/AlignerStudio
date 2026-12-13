import { useMemo, useState, type FormEvent } from "react";
import { clinicalMessage } from "./clinicalText";
import type { MutationOutcome } from "./planningStore";
import type { PlanDocument } from "./types";

const FDI_POSITIONS = [1, 2, 3, 4].flatMap((quadrant) =>
  Array.from({ length: 8 }, (_, position) => quadrant * 10 + position + 1),
);

function outcomeMessage(outcome: MutationOutcome): string {
  switch (outcome.status) {
    case "committed":
      return `Saved on revision ${outcome.version.version_id}.`;
    case "rejected":
      return clinicalMessage(outcome.error.code);
    case "conflict":
      return clinicalMessage("version_conflict");
    case "refused":
      return clinicalMessage(outcome.reason);
    default:
      return "";
  }
}

export function ToothStatusManager({
  plan,
  editable,
  onConfirm,
}: {
  plan: PlanDocument;
  editable: boolean;
  onConfirm: (fdiNumber: number) => Promise<MutationOutcome>;
}) {
  const scanStatuses = useMemo(() => plan.tooth_statuses ?? [], [plan.tooth_statuses]);
  const absentTeeth = useMemo(() => plan.absent_teeth ?? [], [plan.absent_teeth]);
  const availablePositions = useMemo(() => {
    const alreadyClassified = new Set([
      ...scanStatuses.map((record) => record.fdi_number),
      ...absentTeeth.map((record) => record.fdi_number),
    ]);
    return FDI_POSITIONS.filter((fdi) => !alreadyClassified.has(fdi));
  }, [scanStatuses, absentTeeth]);
  const [selectedFdi, setSelectedFdi] = useState<number | null>(availablePositions[0] ?? null);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ error: boolean; text: string } | null>(null);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (selectedFdi === null || !confirmed || !editable || busy) return;
    setBusy(true);
    setFeedback(null);
    try {
      const outcome = await onConfirm(selectedFdi);
      setFeedback({
        error:
          outcome.status === "rejected" ||
          outcome.status === "conflict" ||
          outcome.status === "refused",
        text: outcomeMessage(outcome),
      });
      if (outcome.status === "committed") {
        setConfirmed(false);
        setSelectedFdi(availablePositions.find((fdi) => fdi !== selectedFdi) ?? null);
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="s3-tooth-status-manager" data-testid="tooth-status-manager">
      <h3>Missing tooth</h3>
      <p>Only confirm a tooth as missing when you are certain.</p>
      {absentTeeth.length > 0 ? (
        <p>{absentTeeth.length} missing {absentTeeth.length === 1 ? "tooth" : "teeth"} recorded.</p>
      ) : (
        <p>No missing teeth recorded.</p>
      )}
      {scanStatuses.length === 0 ? (
        <p>There are no accepted tooth identities to edit.</p>
      ) : (
        <form onSubmit={(event) => void submit(event)}>
          <label>
            FDI tooth
            <select
              data-testid="absent-tooth-fdi"
              value={selectedFdi ?? ""}
              disabled={!editable || busy || availablePositions.length === 0}
              onChange={(event) =>
                setSelectedFdi(event.target.value ? Number(event.target.value) : null)
              }
            >
              {availablePositions.map((fdi) => (
                <option key={fdi} value={fdi}>
                  FDI {fdi}
                </option>
              ))}
            </select>
          </label>
          <label className="s3-tooth-status-confirm">
            <input
              type="checkbox"
              checked={confirmed}
              disabled={!editable || busy || selectedFdi === null}
              onChange={(event) => setConfirmed(event.target.checked)}
            />
            Confirm this tooth is missing.
          </label>
          <button
            type="submit"
            className="secondary-button"
            data-testid="absent-tooth-confirm"
            disabled={!editable || busy || selectedFdi === null || !confirmed}
          >
            {busy ? "Saving…" : "Confirm missing"}
          </button>
        </form>
      )}
      {feedback ? (
        <p role={feedback.error ? "alert" : "status"} data-testid="absent-tooth-feedback">
          {feedback.text}
        </p>
      ) : null}
    </section>
  );
}
