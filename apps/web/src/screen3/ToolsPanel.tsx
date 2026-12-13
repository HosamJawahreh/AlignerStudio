/**
 * Treatment plan tool rail, in the Screen 2 contextual-tools language: a compact list of
 * tools floating over the viewport, with the open tool's options in one flyout beside it.
 * One tool is open at a time; background work remains owned by the workspace rather than
 * hidden tool bodies.
 *
 * Tools only drive existing store actions (selection, stage index) and viewport display
 * state. Movement owns the tooth gizmo while open. Current contact and collision findings
 * are drawn on the scan and re-evaluated around a moved tooth. Contact evidence stays
 * separate from an IPR proposal. Attachments are doctor-review geometry attached to a tooth.
 */

import { useEffect, useRef, type ReactNode } from "react";
import { chartOrder, toothNumber } from "./clinicalText";
import { mutationsAllowed, usePlanningState, type PlanningStore } from "./planningStore";
import type { GizmoMode } from "./scene/ToothFrameGizmo";
import { stagingProgress } from "./stagingProgress";
import { StagingPanel } from "./StagingPanel";
import { ScanBaseEditingPanel } from "./ScanBaseEditingPanel";
import { ToothStatusManager } from "./ToothStatusManager";
import { ToothStatusPanel } from "./ToothStatusPanel";
import type { Arch, ToothRef, ToothView } from "./types";
import type { ToothTint } from "./validationStatus";

export type ToolId =
  | "selection"
  | "tooth_status"
  | "scan_base"
  | "movement"
  | "ipr"
  | "attachments"
  | "staging"
  | "validation"
  | "diagnostics";

export interface ToolsPanelProps {
  planning: PlanningStore;
  gizmoMode: GizmoMode;
  onGizmoMode: (mode: GizmoMode) => void;
  ghosts: boolean;
  onGhosts: (visible: boolean) => void;
  /** Advanced staging (the tooth-by-stage table docked over the timeline). */
  advanced?: boolean;
  onAdvanced?: (open: boolean) => void;
  tints: ReadonlyMap<ToothRef, ToothTint>;
  validation: ReactNode;
  history: ReactNode;
  validationStatus: { label: string; tone: string };
  open: ToolId | null;
  onOpenChange: (tool: ToolId | null) => void;
  /**
   * Isolated demo workspace only. Labels its IPR and attachment previews as simulations.
   */
  simulatedPreview?: boolean;
  /** Demo-only bodies. Clinical Screen 3 leaves these unset. */
  ipr?: ReactNode;
  attachments?: ReactNode;
  review?: ReactNode;
  diagnosticSummary?: ReactNode;
}

function stopUiEvent(event: { stopPropagation: () => void }): void {
  event.stopPropagation();
}

function archTeeth(teeth: readonly ToothView[], arch: Arch): ToothView[] {
  return teeth
    .filter((tooth) => tooth.arch === arch)
    .sort((a, b) => chartOrder(a) - chartOrder(b) || a.tooth_ref.localeCompare(b.tooth_ref));
}

function toothClass(tooth: ToothView, selected: boolean, tint: ToothTint | undefined): string {
  const classes = ["s3-chart-tooth"];
  if (selected) classes.push("is-selected");
  if (tooth.role === "EXCLUDED") classes.push("is-excluded");
  else if (tooth.role === "LOCKED") classes.push("is-locked");
  else if (tooth.role === "PASSIVE") classes.push("is-passive");
  if (tooth.requires_review) classes.push("is-review");
  if (tint) classes.push(`is-${tint.kind}`);
  return classes.join(" ");
}

function ToothChart({
  planning,
  tints,
}: {
  planning: PlanningStore;
  tints: ReadonlyMap<ToothRef, ToothTint>;
}) {
  const plan = usePlanningState(planning, (state) => state.plan);
  const selection = usePlanningState(planning, (state) => state.selection);
  if (!plan) return null;
  const rows = (["upper", "lower"] as const)
    .map((arch) => ({ arch, teeth: archTeeth(plan.teeth, arch) }))
    .filter((row) => row.teeth.length > 0);
  return (
    <div className="s3-chart" data-testid="screen3-tooth-list" aria-label="Teeth">
      {rows.map((row) => (
        <div key={row.arch} className="s3-chart-row" data-arch={row.arch}>
          <span className="s3-chart-arch">{row.arch === "upper" ? "Upper" : "Lower"}</span>
          <div className="s3-chart-teeth">
            {row.teeth.map((tooth) => {
              const selected = selection.includes(tooth.tooth_ref);
              const statusHint =
                tooth.status?.status === "PLANNED_EXTRACTION"
                  ? "Planned extraction — not already missing"
                  : tooth.status?.status === "EXISTING"
                    ? "Existing"
                    : null;
              return (
                <button
                  key={tooth.tooth_ref}
                  type="button"
                  className={toothClass(tooth, selected, tints.get(tooth.tooth_ref))}
                  data-testid="screen3-tooth"
                  data-tooth-ref={tooth.tooth_ref}
                  data-role={tooth.role}
                  data-tooth-status={tooth.status?.status ?? "UNAVAILABLE"}
                  data-requires-review={tooth.requires_review ? "true" : "false"}
                  aria-pressed={selected}
                  aria-label={`${toothNumber(tooth)} · ${statusHint ?? "FDI identity not accepted"}`}
                  title={
                    tooth.demo_label
                      ? tooth.demo_label
                      : (statusHint ??
                        (tooth.role === "EXCLUDED"
                          ? "Not planned"
                          : tooth.role === "LOCKED"
                            ? "Locked"
                            : tooth.requires_review
                              ? "Needs review"
                              : undefined))
                  }
                  onClick={(event) => {
                    const additive = event.shiftKey || event.ctrlKey || event.metaKey;
                    planning.select(tooth.tooth_ref, additive ? "toggle" : "replace");
                  }}
                >
                  {tooth.demo_chart_index != null
                    ? String(tooth.demo_chart_index).padStart(2, "0")
                    : toothNumber(tooth)}
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}

interface ToolDef {
  id: ToolId;
  label: string;
  planned?: boolean;
  badge?: ReactNode;
}

export function ToolsPanel({
  planning,
  gizmoMode,
  onGizmoMode,
  ghosts,
  onGhosts,
  advanced = false,
  onAdvanced,
  tints,
  validation,
  history,
  validationStatus,
  open,
  onOpenChange,
  simulatedPreview = false,
  ipr,
  attachments,
  review,
  diagnosticSummary,
}: ToolsPanelProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const onOpenChangeRef = useRef(onOpenChange);
  onOpenChangeRef.current = onOpenChange;
  const plan = usePlanningState(planning, (state) => state.plan);
  const selection = usePlanningState(planning, (state) => state.selection);
  const canEditPlan = usePlanningState(planning, mutationsAllowed) && !simulatedPreview;
  const stageCount = usePlanningState(planning, (state) => state.staging?.stage_count ?? 0);
  const staging = usePlanningState(planning, (state) => state.staging);
  const selectedTooth =
    selection.length === 1
      ? (plan?.teeth.find((tooth) => tooth.tooth_ref === selection[0]) ?? null)
      : null;
  const movingTeeth = simulatedPreview && staging ? stagingProgress(staging).plannedTeeth : null;
  const toggle = (id: ToolId) => onOpenChange(open === id ? null : id);
  useEffect(() => {
    if (!open) return;
    const closeOnOutsideInteraction = (event: Event) => {
      if (!rootRef.current?.contains(event.target as Node)) onOpenChangeRef.current(null);
    };
    document.addEventListener("pointerdown", closeOnOutsideInteraction);
    document.addEventListener("click", closeOnOutsideInteraction);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsideInteraction);
      document.removeEventListener("click", closeOnOutsideInteraction);
    };
  }, [open]);
  const archRefs = (arch: Arch) =>
    (plan?.teeth ?? [])
      .filter((tooth) => tooth.arch === arch && tooth.role !== "EXCLUDED")
      .map((tooth) => tooth.tooth_ref);

  const tools: ToolDef[] = [
    {
      id: "selection",
      label: "Select",
      badge: selection.length > 0 ? selection.length : null,
    },
    { id: "tooth_status", label: "Tooth status", planned: simulatedPreview },
    { id: "scan_base", label: "Scan base" },
    { id: "movement", label: "Movement" },
    {
      id: "staging",
      label: "Staging",
      badge: simulatedPreview
        ? movingTeeth && movingTeeth > 0
          ? movingTeeth
          : null
        : stageCount > 1
          ? stageCount - 1
          : null,
    },
    { id: "attachments", label: "Attachments", planned: !simulatedPreview && !attachments },
    { id: "diagnostics", label: "Diagnosis" },
  ];
  if (simulatedPreview) {
    tools.push({
      id: "validation",
      label: "Review",
      badge: (
        <span
          className={`s3-status-dot is-${validationStatus.tone}`}
          title={validationStatus.label}
          aria-label={validationStatus.label}
        />
      ),
    });
  }

  const body = (id: ToolId): ReactNode => {
    switch (id) {
      case "selection":
        return (
          <>
            <ToothChart planning={planning} tints={tints} />
            <div className="s3-flyout-actions">
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="screen3-select-upper"
                disabled={archRefs("upper").length === 0}
                onClick={() => planning.select(archRefs("upper"))}
              >
                Upper arch
              </button>
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="screen3-select-lower"
                disabled={archRefs("lower").length === 0}
                onClick={() => planning.select(archRefs("lower"))}
              >
                Lower arch
              </button>
              <button
                type="button"
                className="cad-tool-btn"
                data-testid="screen3-select-clear"
                disabled={selection.length === 0}
                onClick={() => planning.select([])}
              >
                Clear
              </button>
            </div>
            <p className="cad-tool-status">Click a tooth here or in the view. Shift-click adds.</p>
          </>
        );
      case "movement":
        return (
          <>
            <div className="s3-flyout-actions" role="group" aria-label="Handle">
              {(
                [
                  ["translate", "Move"],
                  ["rotate", "Rotate"],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  className={`cad-tool-btn ${gizmoMode === mode ? "is-active" : ""}`}
                  aria-pressed={gizmoMode === mode}
                  data-testid={`screen3-tool-gizmo-${mode}`}
                  onClick={() => onGizmoMode(mode)}
                >
                  {label}
                </button>
              ))}
            </div>
            <p className="cad-tool-status" data-testid="screen3-movement-hint">
              {selection.length === 0
                ? "Select a tooth to show its handle."
                : selection.length === 1
                  ? simulatedPreview
                    ? "Drag the handle for a visual preview. This is not a clinical axis."
                    : "Drag the handle. It follows the tooth's own axes; exact values are on the right."
                  : simulatedPreview
                    ? "Several teeth. The preview is visual only and is not saved."
                    : "Several teeth: use the values on the right. Each tooth moves in its own axes."}
            </p>
            <p className="cad-tool-status s3-target-note" data-testid="screen3-movement-target">
              {simulatedPreview
                ? "Visual target only. Nothing is saved as a treatment plan."
                : "Moves set the target. Staging steps the teeth there from the starting position."}
            </p>
          </>
        );
      case "tooth_status":
        return plan ? (
          <div className="s3-tooth-status-tools">
            {selectedTooth ? (
              <ToothStatusPanel
                tooth={selectedTooth}
                editable={canEditPlan}
                onChange={(fdiNumber, status) => planning.changeToothStatus(fdiNumber, status)}
              />
            ) : (
              <p className="cad-tool-status" data-testid="tooth-status-select-hint">
                Select one identified tooth to record existing or planned extraction status.
              </p>
            )}
            <ToothStatusManager
              plan={plan}
              editable={canEditPlan}
              onConfirm={(fdiNumber) => planning.confirmAbsentTooth(fdiNumber)}
            />
          </div>
        ) : null;
      case "scan_base":
        return <ScanBaseEditingPanel context={plan?.scan_base_editing ?? null} />;
      case "staging":
        return (
          <StagingPanel
            planning={planning}
            ghosts={ghosts}
            onGhosts={onGhosts}
            advanced={advanced}
            onAdvanced={onAdvanced}
          />
        );
      case "ipr":
        return ipr ? (
          <>{ipr}</>
        ) : (
          <p className="cad-tool-status" data-testid="screen3-ipr-simulated">
            Simulated IPR preview. No enamel is removed, and this is not a clinical prescription.
          </p>
        );
      case "attachments":
        return attachments ? (
          <>{attachments}</>
        ) : (
          <p className="cad-tool-status" data-testid="screen3-attachments-simulated">
            Simulated attachment preview. Nothing is placed on the tooth, and this is not a clinical
            prescription.
          </p>
        );
      case "validation":
        return review ? (
          <>{review}</>
        ) : (
          <>
            {simulatedPreview ? (
              <p className="cad-tool-status" data-testid="screen3-review-simulated">
                Simulated review. No clinical validation is performed.
              </p>
            ) : null}
            {validation}
            <details className="s3-collapsible" data-testid="screen3-history-panel">
              <summary>History</summary>
              {history}
            </details>
          </>
        );
      case "diagnostics":
        return diagnosticSummary ?? (
          <p className="cad-tool-status">Initial diagnostic summary is not available.</p>
        );
      default:
        return null;
    }
  };

  const openDef = tools.find((tool) => tool.id === open && !tool.planned) ?? null;
  return (
    <div
      ref={rootRef}
      className="cad-contextual-tools is-minimal is-overlay is-treatment"
      data-testid="screen3-tools"
      data-tool-context={simulatedPreview ? "demo" : "treatment"}
      data-simulated={simulatedPreview ? "true" : "false"}
      onPointerDown={stopUiEvent}
    >
      <div className="cad-contextual-tools-label">
        {simulatedPreview ? "Demo" : "Treatment plan"}
      </div>
      <div className="cad-contextual-tools-group" role="toolbar" aria-label="Tools">
        {tools.map((tool) => (
          <div
            key={tool.id}
            className="s3-tool"
            data-testid={`screen3-tool-${tool.id}`}
            data-open={open === tool.id && !tool.planned ? "true" : "false"}
          >
            <button
              type="button"
              className={`cad-tool-btn s3-tool-btn ${open === tool.id ? "is-active" : ""}`}
              aria-expanded={tool.planned ? undefined : open === tool.id}
              aria-disabled={tool.planned || undefined}
              disabled={tool.planned}
              title={tool.planned ? `${tool.label} is not available yet` : undefined}
              data-testid={`screen3-tool-${tool.id}-toggle`}
              onClick={() => toggle(tool.id)}
            >
              <span>{tool.label}</span>
              {tool.planned ? (
                <span className="s3-tool-tag">Planned</span>
              ) : tool.badge != null && tool.badge !== false ? (
                <span className="s3-tool-badge">{tool.badge}</span>
              ) : null}
            </button>
          </div>
        ))}
      </div>
      <div
        className="s3-tool-flyout"
        data-testid="screen3-tool-flyout"
        data-tool={openDef?.id ?? ""}
        hidden={!openDef}
      >
        {tools
          .filter((tool) => !tool.planned)
          .map((tool) => (
            <section
              key={tool.id}
              className="s3-tool-body"
              data-testid={`screen3-tool-${tool.id}-body`}
              aria-label={tool.label}
              hidden={open !== tool.id}
            >
              <div className="cad-contextual-tools-label">{tool.label}</div>
              {tool.id === "ipr" && open !== "ipr" ? null : body(tool.id)}
            </section>
          ))}
      </div>
    </div>
  );
}
