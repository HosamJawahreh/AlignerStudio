import { useState } from "react";
import type { DoctorPrescription, TreatmentSetupDocument } from "@alignerstudio/contracts";

interface TreatmentSetupFoundationProps {
  document?: TreatmentSetupDocument | null;
  prescription?: DoctorPrescription | null;
  /** When the TreatmentSession review bundle already has a setup, never show empty baseline CTAs. */
  sessionSetupPresent?: boolean;
  onAction: (request: {
    action: string;
    setup_id?: string;
    instance_id?: string;
    translation?: number[];
    rotation?: number[];
    comment?: string;
    actor_role?: string;
    status?: string;
    label?: string;
    expected_version?: number;
    coordinate_frame?: string;
    version?: number;
  }) => void;
}

function fieldText(value: string | string[] | undefined): string {
  if (Array.isArray(value)) return value.length ? value.join(", ") : "empty";
  return value ? value : "empty";
}

export function TreatmentSetupFoundation({
  document,
  prescription,
  sessionSetupPresent = false,
  onAction,
}: TreatmentSetupFoundationProps) {
  const setups = document?.setups ?? [];
  const active = setups.find((item) => item.setup_id === document?.active_setup_id) ?? setups[0] ?? null;
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [comment, setComment] = useState("");
  const [translation, setTranslation] = useState("0, 0, 0");
  const [rotation, setRotation] = useState("1, 0, 0, 0");
  const [pending, setPending] = useState(false);
  const selected =
    active?.teeth?.find((tooth) => tooth.instance_id === selectedId) ?? active?.teeth?.[0] ?? null;
  const movementAvailable = selected?.placement?.truth_state !== "NOT_AVAILABLE" && Boolean(selected);
  const surfaces = (active?.teeth ?? []).some(
    (tooth) => tooth.surface_availability === "FACE_INDEX_PARTITION" && tooth.placement?.truth_state !== "NOT_AVAILABLE",
  );

  return (
    <section className="analysis-section" data-testid="treatment-setup-foundation">
      <h3 className="eyebrow">Treatment setup foundation</h3>
      {!active && sessionSetupPresent ? (
        <p data-testid="treatment-setup-session-bound">
          Setup is stored on the TreatmentSession for this case. Open the target layers below — this
          panel does not create a second baseline.
        </p>
      ) : !active ? (
        <>
          <p data-testid="treatment-setup-baseline-empty">
            No setup version yet. A baseline is created from the reviewed segmentation.
          </p>
          <button
            type="button"
            className="secondary-button"
            data-testid="treatment-setup-create-baseline"
            onClick={() => onAction({ action: "create_baseline", actor_role: "doctor" })}
          >
            Create baseline setup
          </button>
        </>
      ) : (
        <>
          <dl className="segmentation-technical-list">
            <div>
              <dt>Version</dt>
              <dd data-testid="treatment-setup-version">
                {active.label ?? "Setup"} · v{active.version ?? 1}
              </dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd data-testid="treatment-setup-status">{active.status ?? "DRAFT"}</dd>
            </div>
            <div>
              <dt>Parent</dt>
              <dd data-testid="treatment-setup-parent">{active.parent_setup_id ?? "baseline"}</dd>
            </div>
            <div>
              <dt>Arch</dt>
              <dd data-testid="treatment-setup-arch">
                {active.arch?.user_arch ?? "NOT_AVAILABLE"} · centerline{" "}
                {active.arch?.geometric_centerline?.state ?? "NOT_AVAILABLE"}
              </dd>
            </div>
          </dl>
          <p data-testid="treatment-setup-prescription">
            Goals {fieldText(prescription?.treatment_goals)} · Notes {fieldText(prescription?.notes)}
          </p>
          <label>
            Tooth
            <select
              data-testid="treatment-setup-tooth"
              value={selected?.instance_id ?? ""}
              onChange={(event) => setSelectedId(event.target.value)}
            >
              {(active.teeth ?? []).map((tooth) => (
                <option key={tooth.instance_id} value={tooth.instance_id}>
                  {tooth.identity_label ? `Doctor-authored ${tooth.identity_label}` : "Unassigned"} ·{" "}
                  {tooth.instance_id}
                </option>
              ))}
            </select>
          </label>
          {movementAvailable ? (
            <form
              data-testid="treatment-setup-refine"
              onSubmit={(event) => {
                event.preventDefault();
                const translationNumbers = translation.split(",").map((item) => Number(item.trim()));
                const rotationNumbers = rotation.split(",").map((item) => Number(item.trim()));
                if (translationNumbers.length !== 3 || rotationNumbers.length !== 4) return;
                if (translationNumbers.some((item) => !Number.isFinite(item))) return;
                if (rotationNumbers.some((item) => !Number.isFinite(item))) return;
                onAction({
                  action: "commit",
                  setup_id: active.setup_id,
                  instance_id: selected?.instance_id,
                  translation: translationNumbers,
                  rotation: rotationNumbers,
                  comment,
                  actor_role: "doctor",
                  expected_version: active.version,
                  coordinate_frame: "WORLD",
                });
                setPending(false);
              }}
            >
              <label>
                Translation
                <input
                  data-testid="treatment-setup-translation"
                  value={translation}
                  onChange={(event) => setTranslation(event.target.value)}
                />
              </label>
              <label>
                Rotation quaternion
                <input
                  data-testid="treatment-setup-rotation"
                  value={rotation}
                  onChange={(event) => setRotation(event.target.value)}
                />
              </label>
              <label>
                Reason
                <input value={comment} onChange={(event) => setComment(event.target.value)} />
              </label>
              <button type="button" data-testid="treatment-setup-preview" onClick={() => setPending(true)}>
                Preview
              </button>
              <button type="submit" data-testid="treatment-setup-commit">
                Commit
              </button>
              <button
                type="button"
                data-testid="treatment-setup-cancel"
                onClick={() => {
                  setPending(false);
                  setTranslation("0, 0, 0");
                  setRotation("1, 0, 0, 0");
                }}
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="treatment-setup-reset"
                onClick={() =>
                  onAction({
                    action: "reset",
                    setup_id: active.setup_id,
                    instance_id: selected?.instance_id,
                    actor_role: "doctor",
                    expected_version: active.version,
                  })
                }
              >
                Reset
              </button>
            </form>
          ) : (
            <p data-testid="treatment-setup-movement-unavailable">
              Direct tooth movement controls are unavailable. This setup has no reviewed crown surface
              and axis for the selected tooth.
            </p>
          )}
          {pending ? (
            <p data-testid="treatment-setup-pending">Pending transform. It is not committed.</p>
          ) : null}
          <p data-testid="treatment-setup-constraints">
            Translation limits {active.constraints?.translation_limits?.availability ?? "NOT_AVAILABLE"} ·
            Root limits {active.constraints?.root_constraints?.availability ?? "NOT_AVAILABLE"}
          </p>
          <p data-testid="treatment-setup-collision">
            Geometric collision {String(active.geometric_contact?.geometric_collision ?? "NOT_AVAILABLE")}
          </p>
          <ul data-testid="treatment-setup-history">
            {(active.history ?? []).map((item) => (
              <li key={`${item.version}-${item.operation}`}>
                v{item.version} {item.operation}
                <button
                  type="button"
                  onClick={() =>
                    onAction({
                      action: "restore",
                      setup_id: active.setup_id,
                      version: item.version,
                      expected_version: active.version,
                      actor_role: "doctor",
                    })
                  }
                >
                  Review v{item.version}
                </button>
              </li>
            ))}
          </ul>
          {!surfaces ? (
            <p data-testid="treatment-setup-surfaces-unavailable">
              Tooth surfaces are unavailable, so the baseline keeps transforms unavailable.
            </p>
          ) : null}
          <button
            type="button"
            className="secondary-button"
            data-testid="treatment-setup-branch"
            onClick={() =>
              onAction({ action: "branch", setup_id: active.setup_id, actor_role: "doctor" })
            }
          >
            Create alternative
          </button>
          <p data-testid="treatment-setup-alternatives">
            {(document?.setups ?? []).map((item) => item.label ?? item.setup_id).join(", ")}
          </p>
          <details>
            <summary>Provenance and validation</summary>
            <p data-testid="treatment-setup-provenance">
              {active.truth_state ?? "COMPUTED"} · clinical verification{" "}
              {active.clinically_verified ? "recorded" : "not recorded"}
            </p>
            <p data-testid="treatment-setup-findings">
              {(active.validation?.findings ?? []).join(", ") || "No validation findings"}
            </p>
          </details>
        </>
      )}
    </section>
  );
}
