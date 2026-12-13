import { useState } from "react";
import type { StagingDocument } from "@alignerstudio/contracts";

interface ApplianceAction {
  action: string;
  staging_id?: string;
  stage_index?: number;
  affected_instances?: string[];
  amount?: number;
  record_id?: string;
  definition_id?: string;
  instance_id?: string;
  placement_stage?: number;
  removal_stage?: number;
  translation?: number[];
  rotation?: number[];
  auxiliary_type?: string;
  actor_role?: string;
  comment?: string;
}

interface AppliancesPanelProps {
  document?: StagingDocument | null;
  onAction: (request: ApplianceAction) => void;
}

export function AppliancesPanel({ document, onAction }: AppliancesPanelProps) {
  const plans = document?.stagings ?? [];
  const active = plans.find((item) => item.staging_id === document?.active_staging_id) ?? plans[0] ?? null;
  const [instances, setInstances] = useState("");
  const [stage, setStage] = useState("1");
  const [amount, setAmount] = useState("");
  const [definitionId, setDefinitionId] = useState("rectangular");
  const [auxiliaryType, setAuxiliaryType] = useState("button");
  const library = active?.attachment_library ?? [];
  const findings = active?.appliance_validation ?? [];

  if (!active) return null;

  return (
    <section className="analysis-section" data-testid="appliances-panel">
      <h3 className="eyebrow">IPR, attachments, and auxiliaries</h3>
      <p data-testid="appliance-library">
        {library.map((item) => item.name).join(" · ") || "No attachment library"}
      </p>
      <p data-testid="appliance-efficacy">
        Attachment efficacy {library[0]?.clinical_efficacy ?? "NOT_AVAILABLE"}
      </p>
      <p data-testid="appliance-ipr-list">
        {(active.ipr_records ?? [])
          .map((record) => {
            const amountLabel = record.amount_state ?? "NOT_AVAILABLE";
            const stale = record.stale ? "stale" : "current";
            return `stage ${record.stage_index}: ${amountLabel} (${stale})`;
          })
          .join(" · ") || "No IPR records"}
      </p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          const affected = instances.split(",").map((item) => item.trim()).filter(Boolean);
          if (affected.length < 2) return;
          const authored = amount.trim() === "" ? undefined : Number(amount);
          onAction({
            action: "create_ipr",
            staging_id: active.staging_id,
            stage_index: Number(stage),
            affected_instances: affected,
            amount: authored,
            actor_role: "doctor",
          });
        }}
      >
        <label>
          IPR stage
          <input data-testid="appliance-ipr-stage" value={stage} onChange={(event) => setStage(event.target.value)} />
        </label>
        <label>
          Instances
          <input
            data-testid="appliance-ipr-instances"
            value={instances}
            onChange={(event) => setInstances(event.target.value)}
          />
        </label>
        <label>
          Amount
          <input
            data-testid="appliance-ipr-amount"
            value={amount}
            onChange={(event) => setAmount(event.target.value)}
          />
        </label>
        <button type="submit" data-testid="appliance-create-ipr">
          Add IPR record
        </button>
      </form>
      <p data-testid="appliance-placement-note">
        Attachment placement needs a crown surface. A missing surface stays unavailable, and no
        attachment position is invented. Derived geometry is not manufacturing output.
      </p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onAction({
            action: "place_attachment",
            staging_id: active.staging_id,
            definition_id: definitionId,
            instance_id: instances.split(",")[0]?.trim() || undefined,
            placement_stage: 0,
            removal_stage: 1,
            actor_role: "doctor",
          });
        }}
      >
        <label>
          Library
          <select
            data-testid="appliance-definition"
            value={definitionId}
            onChange={(event) => setDefinitionId(event.target.value)}
          >
            {library.map((item) => (
              <option key={item.definition_id} value={item.definition_id}>
                {item.name}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" data-testid="appliance-place">
          Place attachment
        </button>
      </form>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onAction({
            action: "create_auxiliary",
            staging_id: active.staging_id,
            auxiliary_type: auxiliaryType,
            placement_stage: 0,
            removal_stage: 1,
            actor_role: "doctor",
          });
        }}
      >
        <label>
          Auxiliary
          <select
            data-testid="appliance-auxiliary-type"
            value={auxiliaryType}
            onChange={(event) => setAuxiliaryType(event.target.value)}
          >
            <option value="button">button</option>
            <option value="hook">hook</option>
            <option value="bite_stop">bite stop</option>
            <option value="ramp">ramp</option>
            <option value="precision_cut">precision cut</option>
            <option value="negative_feature">negative feature</option>
            <option value="pontic_placeholder">pontic placeholder</option>
          </select>
        </label>
        <button type="submit" data-testid="appliance-add-auxiliary">
          Add auxiliary record
        </button>
      </form>
      <p data-testid="appliance-auxiliary-list">
        {(active.auxiliary_records ?? [])
          .map((record) => `${record.auxiliary_type}: ${record.availability ?? "NOT_AVAILABLE"}`)
          .join(" · ") || "No auxiliary records"}
      </p>
      <p data-testid="appliance-findings">{findings.join(", ") || "No appliance findings"}</p>
    </section>
  );
}
