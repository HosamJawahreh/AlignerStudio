import { useState } from "react";
import type { StagingDocument } from "@alignerstudio/contracts";

interface StagingFoundationProps {
  document?: StagingDocument | null;
  onAction: (request: {
    action: string;
    staging_id?: string;
    stage_count?: number;
    stage_index?: number;
    status?: string;
    comment?: string;
    actor_role?: string;
    label?: string;
    affected_instances?: string[];
    amount?: number;
    placement_stage?: number;
    removal_stage?: number;
    instance_id?: string;
    attachment_reference?: string;
  }) => void;
}

export function StagingFoundation({ document, onAction }: StagingFoundationProps) {
  const plans = document?.stagings ?? [];
  const active = plans.find((item) => item.staging_id === document?.active_staging_id) ?? plans[0] ?? null;
  const [count, setCount] = useState("3");
  const [status, setStatus] = useState("PROPOSED");
  const [comment, setComment] = useState("");
  const [iprStage, setIprStage] = useState("1");
  const [iprInstances, setIprInstances] = useState("");
  const [attachmentInstance, setAttachmentInstance] = useState("");
  const [attachmentPlacement, setAttachmentPlacement] = useState("0");
  const [attachmentRemoval, setAttachmentRemoval] = useState("1");
  const [attachmentReference, setAttachmentReference] = useState("");
  const stageIndex = active?.current_stage_index ?? 0;
  const stage = active?.stages?.[stageIndex] ?? active?.stages?.[0] ?? null;
  const geometryMissing = (stage?.teeth ?? []).every(
    (tooth) => tooth.placement?.truth_state === "NOT_AVAILABLE",
  );

  return (
    <section className="analysis-section" data-testid="staging-foundation">
      <h3 className="eyebrow">Staging foundation</h3>
      {!active ? (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            const stageCount = Number(count);
            if (!Number.isInteger(stageCount) || stageCount < 2) return;
            onAction({ action: "generate", stage_count: stageCount, actor_role: "doctor" });
          }}
        >
          <p data-testid="staging-foundation-empty">
            No staging plan yet. Generation uses the current setup and an explicit stage count.
          </p>
          <label>
            Stage count
            <input
              data-testid="staging-stage-count"
              value={count}
              onChange={(event) => setCount(event.target.value)}
            />
          </label>
          <button type="submit" className="secondary-button" data-testid="staging-generate">
            Generate staging
          </button>
        </form>
      ) : (
        <>
          <dl className="segmentation-technical-list">
            <div>
              <dt>Stages</dt>
              <dd data-testid="staging-count">{active.stage_count ?? active.stages?.length ?? 0}</dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd data-testid="staging-status">{active.status ?? "PROPOSED"}</dd>
            </div>
            <div>
              <dt>Current</dt>
              <dd data-testid="staging-current">Stage {stage?.stage_index ?? 0}</dd>
            </div>
            <div>
              <dt>Setup</dt>
              <dd data-testid="staging-source">
                {active.source_setup_id ?? "missing"} · v{active.source_setup_version ?? "?"}
              </dd>
            </div>
          </dl>
          <ol data-testid="staging-timeline">
            {(active.stages ?? []).map((item) => (
              <li key={item.stage_index ?? 0}>Stage {item.stage_index ?? 0}</li>
            ))}
          </ol>
          <div>
            <button
              type="button"
              data-testid="staging-previous"
              onClick={() =>
                onAction({
                  action: "set_current_stage",
                  staging_id: active.staging_id,
                  stage_index: Math.max(0, stageIndex - 1),
                })
              }
            >
              Previous
            </button>
            <button
              type="button"
              data-testid="staging-next"
              onClick={() =>
                onAction({
                  action: "set_current_stage",
                  staging_id: active.staging_id,
                  stage_index: Math.min((active.stages?.length ?? 1) - 1, stageIndex + 1),
                })
              }
            >
              Next
            </button>
          </div>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              const stageCount = Number(count);
              if (!Number.isInteger(stageCount) || stageCount < 2) return;
              onAction({
                action: "set_stage_count",
                staging_id: active.staging_id,
                stage_count: stageCount,
                actor_role: "doctor",
              });
            }}
          >
            <label>
              Stage count
              <input
                data-testid="staging-edit-count"
                value={count}
                onChange={(event) => setCount(event.target.value)}
              />
            </label>
            <button type="submit" data-testid="staging-recompute">
              Recompute stages
            </button>
          </form>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              onAction({
                action: "set_status",
                staging_id: active.staging_id,
                status,
                comment,
                stage_index: stageIndex,
                actor_role: "doctor",
              });
            }}
          >
            <label>
              Status
              <select
                data-testid="staging-status-select"
                value={status}
                onChange={(event) => setStatus(event.target.value)}
              >
                <option value="DRAFT">DRAFT</option>
                <option value="PROPOSED">PROPOSED</option>
                <option value="DOCTOR_REFINED">DOCTOR_REFINED</option>
                <option value="ACCEPTED_FOR_REVIEW">ACCEPTED_FOR_REVIEW</option>
              </select>
            </label>
            <label>
              Comment
              <input
                data-testid="staging-comment"
                value={comment}
                onChange={(event) => setComment(event.target.value)}
              />
            </label>
            <button type="submit" data-testid="staging-save-status">
              Save stage status
            </button>
          </form>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              const affected = iprInstances.split(",").map((item) => item.trim()).filter(Boolean);
              if (affected.length < 2) return;
              onAction({
                action: "add_ipr",
                staging_id: active.staging_id,
                stage_index: Number(iprStage),
                affected_instances: affected,
                actor_role: "doctor",
              });
            }}
          >
            <label>
              IPR stage
              <input
                data-testid="staging-ipr-stage"
                value={iprStage}
                onChange={(event) => setIprStage(event.target.value)}
              />
            </label>
            <label>
              IPR instances
              <input
                data-testid="staging-ipr-instances"
                value={iprInstances}
                onChange={(event) => setIprInstances(event.target.value)}
              />
            </label>
            <button type="submit" data-testid="staging-add-ipr">
              Add IPR timing
            </button>
          </form>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (!attachmentReference.trim() || !attachmentInstance.trim()) return;
              onAction({
                action: "add_attachment",
                staging_id: active.staging_id,
                placement_stage: Number(attachmentPlacement),
                removal_stage: Number(attachmentRemoval),
                instance_id: attachmentInstance.trim(),
                attachment_reference: attachmentReference.trim(),
                actor_role: "doctor",
              });
            }}
          >
            <label>
              Attachment instance
              <input
                data-testid="staging-attachment-instance"
                value={attachmentInstance}
                onChange={(event) => setAttachmentInstance(event.target.value)}
              />
            </label>
            <label>
              Placement
              <input
                data-testid="staging-attachment-placement"
                value={attachmentPlacement}
                onChange={(event) => setAttachmentPlacement(event.target.value)}
              />
            </label>
            <label>
              Removal
              <input
                data-testid="staging-attachment-removal"
                value={attachmentRemoval}
                onChange={(event) => setAttachmentRemoval(event.target.value)}
              />
            </label>
            <label>
              Reference
              <input
                data-testid="staging-attachment-reference"
                value={attachmentReference}
                onChange={(event) => setAttachmentReference(event.target.value)}
              />
            </label>
            <button type="submit" data-testid="staging-add-attachment">
              Add attachment timing
            </button>
          </form>
          {geometryMissing ? (
            <p data-testid="staging-geometry-unavailable">
              Tooth movement on this stage is unavailable. The timeline is still the staging contract.
            </p>
          ) : (
            <p data-testid="staging-movement">
              {(stage?.teeth ?? [])
                .map((tooth) => {
                  const magnitude = tooth.delta_from_previous?.translation_magnitude;
                  return `${tooth.instance_id}: ${magnitude ?? "unavailable"}`;
                })
                .join(" · ")}
            </p>
          )}
          <p data-testid="staging-collision">
            Geometric collision {String(stage?.geometric_contact?.geometric_collision ?? "NOT_AVAILABLE")}
          </p>
          <p data-testid="staging-limits">
            Movement limits {active.prescription?.movement_limit?.availability ?? "NOT_AVAILABLE"}
          </p>
          <p data-testid="staging-events">
            IPR {active.ipr_events?.length ?? 0} · Attachments {active.attachment_events?.length ?? 0}
          </p>
          <details>
            <summary>Provenance and validation</summary>
            <p data-testid="staging-provenance">
              {active.provenance?.interpolation_mode ?? "LINEAR"} · clinical verification{" "}
              {active.clinically_verified ? "recorded" : "not recorded"}
            </p>
            <p data-testid="staging-findings">
              {(active.validation_findings ?? []).join(", ") || "No validation findings"}
            </p>
          </details>
        </>
      )}
    </section>
  );
}
