import { useEffect, useState } from "react";
import type { DoctorFoundation, DoctorPrescription } from "@alignerstudio/contracts";

interface FoundationPanelProps {
  foundation: DoctorFoundation;
  busy?: boolean;
  onTransition: (to: string) => void;
  onSavePrescription: (prescription: DoctorPrescription) => void;
  onReview: (comment: string) => void;
  onViewMode: (mode: "doctor_cad" | "patient_presentation") => void;
}

/**
 * One primary state, one explanation, one action.
 * Technical intake status and audit stay inside the disclosure.
 * The lifecycle label comes from the server projection.
 */
export function FoundationPanel({
  foundation,
  busy = false,
  onTransition,
  onSavePrescription,
  onReview,
  onViewMode,
}: FoundationPanelProps): JSX.Element {
  const { hierarchy, prescription } = foundation;
  const [goal, setGoal] = useState(prescription.treatment_goals);
  const [locks, setLocks] = useState(prescription.locks);
  const [lockDraft, setLockDraft] = useState("");
  const [comment, setComment] = useState("");

  useEffect(() => {
    setGoal(prescription.treatment_goals);
    setLocks(prescription.locks);
  }, [foundation.state_hash, prescription.treatment_goals, prescription.locks]);

  function save(nextLocks: string[] = locks): void {
    onSavePrescription({
      ...prescription,
      treatment_goals: goal,
      locks: nextLocks,
    });
  }

  const doctorCad = foundation.view_mode === "doctor_cad";

  return (
    <section className="cad-inspector-section" data-testid="doctor-foundation">
      <span className="eyebrow">Case</span>
      <h2 data-testid="foundation-primary-state">{hierarchy.primary_state}</h2>
      <p data-testid="foundation-primary-explanation">{hierarchy.primary_explanation}</p>
      {hierarchy.primary_action ? (
        <button
          type="button"
          className="primary-button"
          data-testid="foundation-primary-action"
          disabled={busy}
          onClick={() => onTransition(hierarchy.primary_action!.id)}
        >
          {hierarchy.primary_action.label}
        </button>
      ) : null}

      <label htmlFor="doctor-treatment-goal">Treatment goal</label>
      <input
        id="doctor-treatment-goal"
        data-testid="doctor-treatment-goal"
        value={goal}
        onChange={(event) => setGoal(event.target.value)}
      />
      <label htmlFor="doctor-lock">Lock</label>
      <input
        id="doctor-lock"
        data-testid="doctor-lock"
        value={lockDraft}
        onChange={(event) => setLockDraft(event.target.value)}
        placeholder="Tooth or object id"
      />
      <button
        type="button"
        className="secondary-button"
        data-testid="add-doctor-lock"
        disabled={busy || lockDraft.trim() === ""}
        onClick={() => {
          const next = [...locks, lockDraft.trim()];
          setLocks(next);
          setLockDraft("");
          save(next);
        }}
      >
        Add lock
      </button>
      {locks.length > 0 ? (
        <ul data-testid="doctor-locks">
          {locks.map((lock, index) => (
            <li key={`${lock}-${index}`}>{lock}</li>
          ))}
        </ul>
      ) : null}
      <button
        type="button"
        className="secondary-button"
        data-testid="save-doctor-prescription"
        disabled={busy}
        onClick={() => save()}
      >
        Save doctor inputs
      </button>

      <label htmlFor="doctor-review-comment">Review comment</label>
      <input
        id="doctor-review-comment"
        data-testid="doctor-review-comment"
        value={comment}
        onChange={(event) => setComment(event.target.value)}
      />
      <button
        type="button"
        className="secondary-button"
        data-testid="record-review-comment"
        disabled={busy || comment.trim() === ""}
        onClick={() => {
          onReview(comment.trim());
          setComment("");
        }}
      >
        Record comment
      </button>

      <div data-testid="presentation-mode" data-view-mode={foundation.view_mode}>
        <button
          type="button"
          className="secondary-button"
          data-testid="view-doctor-cad"
          aria-pressed={doctorCad}
          disabled={busy || doctorCad}
          onClick={() => onViewMode("doctor_cad")}
        >
          Doctor CAD view
        </button>
        <button
          type="button"
          className="secondary-button"
          data-testid="view-patient-presentation"
          aria-pressed={!doctorCad}
          disabled={busy || !doctorCad}
          onClick={() => onViewMode("patient_presentation")}
        >
          Patient presentation view
        </button>
        <p data-testid="presentation-boundary">
          {doctorCad
            ? "Synthetic gingiva stays hidden in this view."
            : "Synthetic gingiva may be shown. It remains presentation-only."}
        </p>
      </div>

      <details data-testid="foundation-technical-details">
        <summary>Technical details</summary>
        <div className="cad-stat-row">
          <span>Intake status</span>
          <strong data-testid="technical-intake-status">{foundation.technical_intake_status}</strong>
        </div>
        <ul data-testid="foundation-audit">
          {foundation.audit.map((event) => (
            <li key={event.id}>
              {event.actor_role}: {event.previous_state ?? "none"} → {event.new_state ?? "none"}
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
