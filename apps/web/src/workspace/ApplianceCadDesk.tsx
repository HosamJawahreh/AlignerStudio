/**
 * UX-5 — Contextual IPR / Attachment / Auxiliary CAD desk.
 * Compact inspectors only. Reuses proposal + staging appliance APIs.
 */

import type {
  ApplianceRecord,
  AttachmentDefinition,
  StagingDocument,
  StagingPlan,
} from "@alignerstudio/contracts";
import type { ReviewAttachmentSite, ReviewIPRSite } from "../review/types";
import type { AttachmentEditorState, AttachmentType } from "../viewer/fv07Attachment";
import { displayedStatus } from "../viewer/fv07Attachment";
import {
  AUXILIARY_TYPES,
  activeStagingPlan,
  applianceTruthNotes,
  clinicalEfficacyLabel,
  IPR_UI_AMOUNT_STEP,
  manufacturingReadyLabel,
  nextIprAmount,
  type ApplianceMode,
  type AuxiliaryType,
} from "./appliancePresentation";

export interface ApplianceToolRailProps {
  mode: ApplianceMode;
  onModeChange: (mode: ApplianceMode) => void;
}

export function ApplianceToolRail({ mode, onModeChange }: ApplianceToolRailProps): JSX.Element {
  const tools: { id: Exclude<ApplianceMode, null>; label: string }[] = [
    { id: "ipr", label: "IPR" },
    { id: "attachment", label: "Attachment" },
    { id: "auxiliary", label: "Auxiliary" },
  ];
  return (
    <section className="appliance-tool-rail" data-testid="appliance-tool-rail" aria-label="Appliance tools">
      <span className="eyebrow">Appliances</span>
      <div className="setup-tool-row" role="toolbar">
        {tools.map((tool) => (
          <button
            key={tool.id}
            type="button"
            className={`setup-tool-chip${mode === tool.id ? " is-active" : ""}`}
            data-testid={`appliance-tool-${tool.id}`}
            aria-pressed={mode === tool.id}
            onClick={() => onModeChange(mode === tool.id ? null : tool.id)}
          >
            {tool.label}
          </button>
        ))}
      </div>
    </section>
  );
}

export interface IprCadInspectorProps {
  sites: readonly ReviewIPRSite[];
  selectedSiteId: string | null;
  onSelectSite: (siteId: string) => void;
  onAmountChange: (siteId: string, amount: number) => void;
  onResetAmount: (siteId: string) => void;
  onAccept?: (siteId: string) => void;
  showAllIpr: boolean;
  onToggleShowAll: (show: boolean) => void;
  stagingRecords?: readonly ApplianceRecord[];
  onEditStagingIpr?: (recordId: string, amount: number) => void;
  onCreateStagingIpr?: (amount: number) => void;
  canCreateStagingIpr?: boolean;
  stageIndex: number;
  experienceMode: "doctor" | "technical";
  staleNote?: string | null;
}

export function IprCadInspector({
  sites,
  selectedSiteId,
  onSelectSite,
  onAmountChange,
  onResetAmount,
  onAccept,
  showAllIpr,
  onToggleShowAll,
  stagingRecords = [],
  onEditStagingIpr,
  onCreateStagingIpr,
  canCreateStagingIpr = false,
  stageIndex,
  experienceMode,
  staleNote = null,
}: IprCadInspectorProps): JSX.Element {
  const truth = applianceTruthNotes();
  const selected = sites.find((site) => site.siteId === selectedSiteId) ?? sites[0] ?? null;
  const stagingActive = stagingRecords.filter((r) => r.status !== "REMOVED");
  const selectedStaging =
    stagingActive.find((r) => r.record_id && selected?.siteId && r.record_id === selected.siteId) ??
    stagingActive.find((r) => r.stage_index === stageIndex) ??
    stagingActive[0] ??
    null;

  return (
    <section className="appliance-cad-inspector" data-testid="ipr-cad-inspector">
      <header className="appliance-cad-header">
        <span className="eyebrow">IPR</span>
        <button
          type="button"
          className={`setup-tool-chip${showAllIpr ? " is-active" : ""}`}
          data-testid="ipr-show-all"
          aria-pressed={showAllIpr}
          onClick={() => onToggleShowAll(!showAllIpr)}
        >
          {showAllIpr ? "All IPR" : "Selected contact"}
        </button>
      </header>

      {staleNote ? (
        <p className="appliance-stale" data-testid="ipr-stale-note">
          STALE · {staleNote}
        </p>
      ) : null}

      <p className="setup-tool-note" data-testid="ipr-clinical-limit">
        Clinical IPR limit unavailable
      </p>
      <p className="setup-tool-note" data-testid="ipr-truth-note">
        Geometric contact ≠ clinical feasibility. Limit: {truth.clinicalIprLimit}.
      </p>

      {sites.length === 0 && stagingActive.length === 0 ? (
        <p className="setup-tool-note" data-testid="ipr-empty">
          No IPR contact sites available. Empty does not mean IPR is unnecessary.
        </p>
      ) : (
        <ul className="appliance-site-list" data-testid="ipr-site-list">
          {(showAllIpr ? sites : selected ? [selected] : sites.slice(0, 1)).map((site) => {
            const amount = site.proposedAmount ?? site.doctorEnteredAmount ?? 0;
            const active = site.siteId === (selected?.siteId ?? selectedSiteId);
            return (
              <li key={site.siteId} className={active ? "is-selected" : ""}>
                <button
                  type="button"
                  className="appliance-site-button"
                  data-testid={`ipr-select-${site.siteId}`}
                  onClick={() => onSelectSite(site.siteId)}
                >
                  <strong>
                    {labelTooth(site.toothA, experienceMode)} · {labelTooth(site.toothB, experienceMode)}
                  </strong>
                  <small>
                    Stage {site.stage ?? "—"} · {site.status.replaceAll("_", " ")}
                  </small>
                </button>
                {active ? (
                  <div className="ipr-amount-controls" data-testid="ipr-amount-controls">
                    <span>Amount</span>
                    <button
                      type="button"
                      data-testid="ipr-decrement"
                      onClick={() => onAmountChange(site.siteId, nextIprAmount(amount, -1))}
                    >
                      −
                    </button>
                    <strong data-testid="ipr-amount-value">{amount.toFixed(2)}</strong>
                    <button
                      type="button"
                      data-testid="ipr-increment"
                      onClick={() => onAmountChange(site.siteId, nextIprAmount(amount, 1))}
                    >
                      +
                    </button>
                    <small>step {IPR_UI_AMOUNT_STEP} (UI)</small>
                    <button
                      type="button"
                      className="secondary-button"
                      data-testid="ipr-apply"
                      onClick={() => onAmountChange(site.siteId, clampDisplay(amount))}
                    >
                      Apply
                    </button>
                    <button
                      type="button"
                      className="secondary-button"
                      data-testid="ipr-reset"
                      onClick={() => onResetAmount(site.siteId)}
                    >
                      Reset
                    </button>
                    {onAccept ? (
                      <button
                        type="button"
                        className="secondary-button"
                        data-testid="ipr-accept"
                        onClick={() => onAccept(site.siteId)}
                      >
                        Accept
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>
      )}

      {selectedStaging ? (
        <div className="appliance-staging-record" data-testid="ipr-staging-record">
          <span className="eyebrow">Staging record</span>
          <strong>
            Stage {selectedStaging.stage_index ?? "—"} ·{" "}
            {selectedStaging.amount_state ?? "NOT_AVAILABLE"}
            {selectedStaging.stale ? " · STALE" : ""}
          </strong>
          {selectedStaging.amount != null ? (
            <small data-testid="ipr-staging-amount">{Number(selectedStaging.amount).toFixed(2)}</small>
          ) : (
            <small>Amount NOT_AVAILABLE</small>
          )}
          {onEditStagingIpr && selectedStaging.record_id && !selectedStaging.stale ? (
            <div className="ipr-amount-controls">
              <button
                type="button"
                data-testid="ipr-staging-decrement"
                onClick={() =>
                  onEditStagingIpr(
                    selectedStaging.record_id!,
                    nextIprAmount(selectedStaging.amount ?? 0, -1),
                  )
                }
              >
                −
              </button>
              <button
                type="button"
                data-testid="ipr-staging-increment"
                onClick={() =>
                  onEditStagingIpr(
                    selectedStaging.record_id!,
                    nextIprAmount(selectedStaging.amount ?? 0, 1),
                  )
                }
              >
                +
              </button>
            </div>
          ) : null}
        </div>
      ) : null}

      {canCreateStagingIpr && onCreateStagingIpr ? (
        <button
          type="button"
          className="secondary-button"
          data-testid="ipr-create-staging"
          onClick={() => onCreateStagingIpr(0.1)}
        >
          Create staging IPR at stage {stageIndex}
        </button>
      ) : null}
    </section>
  );
}

export interface AttachmentCadInspectorProps {
  library: readonly AttachmentDefinition[];
  selectedDefinitionId: string | null;
  onSelectDefinition: (definitionId: string) => void;
  editor: AttachmentEditorState | null;
  onArmPlace: () => void;
  onCommitStaging: () => void;
  canCommitStaging: boolean;
  placementUnavailableReason?: string | null;
  stagingRecords?: readonly ApplianceRecord[];
  proposalSites?: readonly ReviewAttachmentSite[];
  experienceMode: "doctor" | "technical";
}

export function AttachmentCadInspector({
  library,
  selectedDefinitionId,
  onSelectDefinition,
  editor,
  onArmPlace,
  onCommitStaging,
  canCommitStaging,
  placementUnavailableReason = null,
  stagingRecords = [],
  proposalSites = [],
  experienceMode,
}: AttachmentCadInspectorProps): JSX.Element {
  const selected =
    library.find((item) => item.definition_id === selectedDefinitionId) ?? library[0] ?? null;
  const selectedRecord =
    editor?.records.find((item) => item.lineageId === editor.selectedLineageId) ?? null;
  const previewStatus = selectedRecord
    ? displayedStatus(selectedRecord, editor!.observedSetupVersionId)
    : "PRESENTATION_ONLY";

  return (
    <section className="appliance-cad-inspector" data-testid="attachment-cad-inspector">
      <header className="appliance-cad-header">
        <span className="eyebrow">Attachment library</span>
      </header>
      <p className="setup-tool-note" data-testid="attachment-efficacy">
        Clinical efficacy: {clinicalEfficacyLabel(selected)}
      </p>
      <p className="setup-tool-note" data-testid="attachment-mfg">
        manufacturing_ready = {manufacturingReadyLabel(selected)}
      </p>

      {library.length === 0 ? (
        <p className="setup-tool-note" data-testid="attachment-library-empty">
          No library definitions on the active staging plan.
        </p>
      ) : (
        <ul className="attachment-library-list" data-testid="attachment-library-list">
          {library.map((item) => (
            <li key={item.definition_id}>
              <button
                type="button"
                className={`attachment-library-item${
                  item.definition_id === (selected?.definition_id ?? selectedDefinitionId)
                    ? " is-selected"
                    : ""
                }`}
                data-testid={`attachment-def-${item.definition_id}`}
                onClick={() => item.definition_id && onSelectDefinition(item.definition_id)}
              >
                <strong>{item.name ?? item.definition_id}</strong>
                <small>
                  {item.type ?? item.definition_id} · efficacy{" "}
                  {clinicalEfficacyLabel(item)}
                </small>
              </button>
            </li>
          ))}
        </ul>
      )}

      {placementUnavailableReason ? (
        <p className="appliance-stale" data-testid="attachment-placement-unavailable">
          {placementUnavailableReason}
        </p>
      ) : (
        <div className="attachment-place-actions">
          <button
            type="button"
            className="secondary-button"
            data-testid="attachment-arm-place"
            onClick={onArmPlace}
          >
            {editor?.placeArmed ? "Click crown surface…" : "Preview on selected tooth"}
          </button>
          <button
            type="button"
            className="secondary-button"
            data-testid="attachment-commit"
            disabled={!canCommitStaging}
            onClick={onCommitStaging}
          >
            Commit placement
          </button>
        </div>
      )}

      {selectedRecord ? (
        <div className="appliance-preview-meta" data-testid="attachment-preview">
          <span className="eyebrow">Preview</span>
          <strong>
            {selectedRecord.attachmentType} · {previewStatus}
          </strong>
          <small>
            PRESENTATION_ONLY until commit · tooth {selectedRecord.toothInstanceId}
            {experienceMode === "technical" ? ` · v${selectedRecord.version}` : ""}
          </small>
        </div>
      ) : (
        <p className="setup-tool-note">Select a library item, then preview on a crown surface.</p>
      )}

      {stagingRecords.length > 0 ? (
        <ul className="appliance-site-list" data-testid="attachment-staging-list">
          {stagingRecords.map((record) => (
            <li key={record.record_id ?? `${record.instance_id}-${record.placement_stage}`}>
              <strong>
                {record.instance_id ?? "—"} · stages {record.placement_stage}–
                {record.removal_stage}
              </strong>
              <small>
                {record.stale ? "STALE" : "current"} ·{" "}
                {record.clinical_efficacy ?? "NOT_AVAILABLE"}
              </small>
            </li>
          ))}
        </ul>
      ) : null}

      {proposalSites.length > 0 ? (
        <p className="setup-tool-note" data-testid="attachment-proposal-count">
          Review proposals: {proposalSites.length} (accept/reject in review fold)
        </p>
      ) : null}
    </section>
  );
}

export interface AuxiliaryCadInspectorProps {
  plan: StagingPlan | null;
  selectedType: AuxiliaryType;
  onSelectType: (type: AuxiliaryType) => void;
  onCreate: () => void;
  canCreate: boolean;
  stageIndex: number;
}

export function AuxiliaryCadInspector({
  plan,
  selectedType,
  onSelectType,
  onCreate,
  canCreate,
  stageIndex,
}: AuxiliaryCadInspectorProps): JSX.Element {
  const records = plan?.auxiliary_records ?? [];
  return (
    <section className="appliance-cad-inspector" data-testid="auxiliary-cad-inspector">
      <header className="appliance-cad-header">
        <span className="eyebrow">Auxiliary</span>
      </header>
      <p className="setup-tool-note" data-testid="auxiliary-geometry-note">
        Derived geometry: NOT_AVAILABLE. Metadata records only — not clinical solids.
      </p>
      <label>
        Type
        <select
          data-testid="auxiliary-type"
          value={selectedType}
          onChange={(event) => onSelectType(event.target.value as AuxiliaryType)}
        >
          {AUXILIARY_TYPES.map((type) => (
            <option key={type} value={type}>
              {type.replaceAll("_", " ")}
            </option>
          ))}
        </select>
      </label>
      <button
        type="button"
        className="secondary-button"
        data-testid="auxiliary-create"
        disabled={!canCreate}
        onClick={onCreate}
      >
        Add metadata at stage {stageIndex}
      </button>
      <ul className="appliance-site-list" data-testid="auxiliary-list">
        {records.length === 0 ? (
          <li>
            <small>No auxiliary records</small>
          </li>
        ) : (
          records.map((record) => (
            <li key={record.record_id ?? `${record.auxiliary_type}-${record.placement_stage}`}>
              <strong>{record.auxiliary_type}</strong>
              <small>
                {record.availability ?? "NOT_AVAILABLE"}
                {record.stale ? " · STALE" : ""}
              </small>
            </li>
          ))
        )}
      </ul>
    </section>
  );
}

export interface ApplianceCadDeskProps {
  mode: ApplianceMode;
  document: StagingDocument | null;
  iprProps: IprCadInspectorProps;
  attachmentProps: Omit<AttachmentCadInspectorProps, "library" | "stagingRecords"> & {
    draftType: AttachmentType;
  };
  auxiliaryProps: Omit<AuxiliaryCadInspectorProps, "plan">;
}

export function ApplianceCadDesk({
  mode,
  document,
  iprProps,
  attachmentProps,
  auxiliaryProps,
}: ApplianceCadDeskProps): JSX.Element | null {
  if (!mode) return null;
  const plan = activeStagingPlan(document);
  if (mode === "ipr") {
    return (
      <IprCadInspector
        {...iprProps}
        stagingRecords={plan?.ipr_records ?? []}
      />
    );
  }
  if (mode === "attachment") {
    return (
      <AttachmentCadInspector
        {...attachmentProps}
        library={plan?.attachment_library ?? fallbackLibrary()}
        stagingRecords={plan?.attachment_records ?? []}
      />
    );
  }
  return <AuxiliaryCadInspector {...auxiliaryProps} plan={plan} />;
}

function fallbackLibrary(): AttachmentDefinition[] {
  return [
    {
      definition_id: "rectangular",
      name: "Rectangular",
      type: "rectangular",
      clinical_efficacy: "NOT_AVAILABLE",
      manufacturing_ready: false,
    },
    {
      definition_id: "ellipsoid",
      name: "Ellipsoid",
      type: "ellipsoid",
      clinical_efficacy: "NOT_AVAILABLE",
      manufacturing_ready: false,
    },
  ];
}

function labelTooth(value: number | string, mode: "doctor" | "technical"): string {
  if (mode === "technical") return String(value);
  return typeof value === "number" ? String(value) : String(value);
}

function clampDisplay(amount: number): number {
  return Math.round(Math.max(0, amount) * 100) / 100;
}
