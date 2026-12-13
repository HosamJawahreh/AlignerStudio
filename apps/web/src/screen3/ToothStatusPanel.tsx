import { useEffect, useState, type FormEvent } from "react";
import { clinicalMessage, toothName } from "./clinicalText";
import type { MutationOutcome } from "./planningStore";
import type { ToothStatusChangeValue, ToothView } from "./types";

const STATUS_LABELS: Record<ToothStatusChangeValue, string> = {
  EXISTING: "Existing",
  PLANNED_EXTRACTION: "Planned extraction",
};

function isToothStatus(value: string): value is ToothStatusChangeValue {
  return value === "EXISTING" || value === "PLANNED_EXTRACTION";
}

function statusNote(status: ToothStatusChangeValue): string {
  switch (status) {
    case "PLANNED_EXTRACTION":
      return "Planned extraction; the tooth is not treated as already missing. Original scan geometry is unchanged.";
    default:
      return "Existing. This status does not edit the source scan geometry.";
  }
}

export function ToothStatusPanel({
  tooth,
  editable,
  onChange,
}: {
  tooth: ToothView;
  editable: boolean;
  onChange: (fdiNumber: number, status: ToothStatusChangeValue) => Promise<MutationOutcome>;
}) {
  const [nextStatus, setNextStatus] = useState<ToothStatusChangeValue>(
    tooth.status?.status ?? "EXISTING",
  );
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<{ error: boolean; text: string } | null>(null);

  useEffect(() => {
    setNextStatus(tooth.status?.status ?? "EXISTING");
    setFeedback(null);
  }, [tooth.tooth_ref, tooth.status?.status]);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (tooth.accepted_fdi === null || !editable || saving) return;
    setSaving(true);
    setFeedback(null);
    try {
      const result = await onChange(tooth.accepted_fdi, nextStatus);
      if (result.status === "committed") {
        setFeedback({
          error: false,
          text: `Saved on revision ${result.version.version_id}.`,
        });
      } else if (result.status === "rejected") {
        setFeedback({ error: true, text: clinicalMessage(result.error.code) });
      } else if (result.status === "conflict") {
        setFeedback({ error: true, text: clinicalMessage("version_conflict") });
      } else if (result.status === "refused") {
        setFeedback({ error: true, text: clinicalMessage(result.reason) });
      }
    } finally {
      setSaving(false);
    }
  };

  const record = tooth.status;
  const fdi = tooth.accepted_fdi;

  return (
    <section
      className="s3-tooth-status-panel"
      aria-label="Tooth status"
      data-testid="tooth-status-panel"
      data-tooth-ref={tooth.tooth_ref}
    >
      <header>
        <strong>Tooth status</strong>
        <span data-testid="tooth-status-current">
          {record ? STATUS_LABELS[record.status] : "Identity not accepted"}
        </span>
      </header>
      {!fdi || !record ? (
        <p role="status">Status changes require an accepted FDI identity from Verify Teeth.</p>
      ) : (
        <>
          <p>
            FDI {fdi}
            {toothName(fdi) ? ` · ${toothName(fdi)}` : ""}
          </p>
          <p data-testid="tooth-status-note">{statusNote(record.status)}</p>
          <form onSubmit={(event) => void submit(event)}>
            <label>
              Set status
              <select
                data-testid="tooth-status-select"
                value={nextStatus}
                disabled={!editable || saving}
                onChange={(event) => {
                  if (isToothStatus(event.target.value)) setNextStatus(event.target.value);
                }}
              >
                {Object.entries(STATUS_LABELS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="submit"
              className="secondary-button"
              data-testid="tooth-status-save"
              disabled={!editable || saving || nextStatus === record.status}
            >
              {saving ? "Saving…" : "Save status"}
            </button>
          </form>
        </>
      )}
      {feedback ? (
        <p role={feedback.error ? "alert" : "status"} data-testid="tooth-status-feedback">
          {feedback.text}
        </p>
      ) : null}
    </section>
  );
}
