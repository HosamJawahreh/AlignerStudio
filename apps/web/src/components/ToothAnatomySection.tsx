import { useState } from "react";
import type { ToothAnatomyReport, ToothAnatomyTooth } from "@alignerstudio/contracts";
import { doctorizeLabel, doctorStatusLabel } from "../workspace/doctorTerminology";

interface ToothAnatomySectionProps {
  anatomy?: ToothAnatomyReport | null;
  hasReview: boolean;
  selectedInstanceId?: string | null;
  onAdjustAxis?: (instanceId: string, direction: number[], comment: string) => void;
}

function statusLabel(value?: string | null): string {
  return value && value.length > 0 ? doctorStatusLabel(value) : "Unavailable";
}

function landmarkSummary(tooth?: ToothAnatomyTooth): string {
  const landmarks = tooth?.landmarks ?? {};
  const states = Object.values(landmarks).map((item) => item.state ?? "NOT_AVAILABLE");
  if (states.length === 0) return "Unavailable";
  if (states.every((state) => state === "NOT_AVAILABLE")) return "Unavailable";
  return states.includes("DOCTOR_AUTHORED")
    ? "Doctor-authored"
    : statusLabel(states[0]);
}

export function ToothAnatomySection({
  anatomy,
  hasReview,
  selectedInstanceId,
  onAdjustAxis,
}: ToothAnatomySectionProps) {
  const [direction, setDirection] = useState("0, 0, 1");
  const [comment, setComment] = useState("");
  if (!hasReview) return null;
  const teeth = anatomy?.teeth ?? [];
  const selected =
    teeth.find((tooth) => tooth.instance_id === selectedInstanceId) ?? teeth[0] ?? null;
  const identity = selected?.doctor_authored_identity?.label
    ? `Doctor-authored ${selected.doctor_authored_identity.label}`
    : "Unassigned";
  const axisKind = selected?.axis?.kind ?? selected?.axis?.state ?? "NOT_AVAILABLE";
  const centerline = anatomy?.arch?.geometric_centerline;
  const canAdjust = axisKind === "CROWN_COMPUTED" && selected?.instance_id && onAdjustAxis;

  return (
    <section className="segmentation-instance-inspector" data-testid="tooth-anatomy-section">
      <span className="eyebrow">Tooth anatomy</span>
      <h2>Observed geometry and computed descriptors</h2>
      {!anatomy ? (
        <p data-testid="tooth-anatomy-missing">Anatomy intelligence is not on this review yet.</p>
      ) : (
        <dl className="segmentation-technical-list">
          <div>
            <dt>Identity</dt>
            <dd data-testid="tooth-anatomy-identity">{identity}</dd>
          </div>
          <div>
            <dt>Geometry</dt>
            <dd data-testid="tooth-anatomy-geometry">{statusLabel(selected?.geometry_availability)}</dd>
          </div>
          <div>
            <dt>Surfaces</dt>
            <dd data-testid="tooth-anatomy-surfaces">{statusLabel(selected?.surface_availability)}</dd>
          </div>
          <div>
            <dt>Axis</dt>
            <dd data-testid="tooth-anatomy-axis">{statusLabel(axisKind)}</dd>
          </div>
          <div>
            <dt>Landmarks</dt>
            <dd data-testid="tooth-anatomy-landmarks">{landmarkSummary(selected ?? undefined)}</dd>
          </div>
          <div>
            <dt>Arch</dt>
            <dd data-testid="tooth-anatomy-arch">
              {anatomy.arch?.arch ?? "Unavailable"} · {statusLabel(anatomy.arch?.truth)}
            </dd>
          </div>
          <div>
            <dt>Centerline</dt>
            <dd data-testid="tooth-anatomy-centerline">
              {centerline?.state === "COMPUTED"
                ? "Ready geometric centerline"
                : statusLabel(centerline?.state)}
            </dd>
          </div>
          <div>
            <dt>Review</dt>
            <dd>
              {statusLabel(selected?.review_state)} · {statusLabel(selected?.truth_state)}
            </dd>
          </div>
        </dl>
      )}
      {selected?.axis?.kind === "DOCTOR_ADJUSTED" ? (
        <p data-testid="tooth-anatomy-adjusted">
          Doctor-adjusted axis · {selected.axis.actor_role ?? "doctor"}
          {selected.axis.comment ? ` · ${selected.axis.comment}` : ""}
        </p>
      ) : null}
      {canAdjust ? (
        <form
          data-testid="tooth-anatomy-adjust"
          onSubmit={(event) => {
            event.preventDefault();
            const numbers = direction.split(",").map((item) => Number(item.trim()));
            if (numbers.length !== 3 || numbers.some((item) => !Number.isFinite(item))) return;
            onAdjustAxis?.(selected.instance_id ?? "", numbers, comment);
          }}
        >
          <label>
            Unit axis
            <input
              data-testid="tooth-anatomy-direction"
              value={direction}
              onChange={(event) => setDirection(event.target.value)}
            />
          </label>
          <label>
            Reason
            <input
              data-testid="tooth-anatomy-comment"
              value={comment}
              onChange={(event) => setComment(event.target.value)}
            />
          </label>
          <button type="submit">Record axis adjustment</button>
        </form>
      ) : (
        <p data-testid="tooth-anatomy-adjust-unavailable">Axis adjustment is unavailable.</p>
      )}
      <details>
        <summary>Provenance</summary>
        <p data-testid="tooth-anatomy-provenance">
          {anatomy?.contract_version ?? "unavailable"} · {statusLabel(selected?.validation_state)} ·
          clinical verification {selected?.clinically_verified === true ? "recorded" : "not recorded"}
        </p>
        <p>
          {doctorizeLabel(
            "Roots, cusp tips, incisal edges, gingiva, CEJ, and clinical centers stay NOT_AVAILABLE unless a source and method are recorded.",
          )}
        </p>
      </details>
    </section>
  );
}
