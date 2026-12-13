/**
 * V1.1 / UX-3 — Professional orthodontic dental map / tooth table.
 * Presentation labels only in Doctor Mode. Raw toothRef stays in Technical Mode / title.
 */

import type { SegmentationReviewModel } from "../interaction/model";
import type { ReviewToothMesh } from "../review/types";
import {
  dentalMapCellLabel,
  doctorModeToothLabel,
  type PresentationToothLabel,
} from "./presentationLayer";
import type { DentalSurfaceMode } from "./setupDeskStore";
import { ToothCadTable, type ToothApplianceIndicator } from "./ToothCadTable";

export interface DentalMapProps {
  labels: readonly PresentationToothLabel[];
  kind: SegmentationReviewModel["kind"];
  selectedKeys: readonly string[];
  hoveredKey: string | null;
  hiddenToothRefs?: ReadonlySet<string>;
  experienceMode?: "doctor" | "technical";
  surfaceMode?: DentalSurfaceMode;
  onSurfaceModeChange?: (mode: DentalSurfaceMode) => void;
  teeth?: readonly ReviewToothMesh[];
  /** UX-4 staging table columns (Δ movement from rate). */
  stagingMetrics?: boolean;
  stageIndex?: number;
  applianceIndicators?: readonly ToothApplianceIndicator[];
  onApplianceIndicator?: (toothRef: string, kind: "ipr" | "attachment" | "auxiliary") => void;
  /** Compact CAD navigation — less chrome, no table toggle by default. */
  compact?: boolean;
  onSelect: (toothRef: string, additive: boolean) => void;
  onHover: (toothRef: string | null) => void;
}

export function DentalMap({
  labels,
  kind,
  selectedKeys,
  hoveredKey,
  hiddenToothRefs,
  experienceMode = "doctor",
  surfaceMode = "map",
  onSurfaceModeChange,
  teeth = [],
  stagingMetrics = false,
  stageIndex,
  applianceIndicators = [],
  onApplianceIndicator,
  compact = false,
  onSelect,
  onHover,
}: DentalMapProps): JSX.Element {
  const blocked =
    kind === "blocked_by_environment" ||
    kind === "failed" ||
    kind === "not_available" ||
    kind === "not_run";
  const upper = labels.filter((entry) => entry.arch === "upper");
  const lower = labels.filter((entry) => entry.arch === "lower");
  const other = labels.filter((entry) => entry.arch == null);
  const positional = labels.some((entry) => entry.numberingScheme === "positional");

  return (
    <div
      className={`dental-cad-map${compact ? " is-compact" : ""}`}
      data-testid="dental-arch-map"
      data-map-state={blocked ? "unavailable" : labels.length === 0 ? "empty" : "ready"}
      data-surface-mode={surfaceMode}
      data-experience-mode={experienceMode}
      data-compact={compact ? "true" : "false"}
      onMouseLeave={() => onHover(null)}
    >
      {compact && experienceMode === "doctor" ? (
        positional ? (
          <div className="dental-cad-map-header is-minimal">
            <small data-testid="dental-map-presentation-note">Identity unresolved</small>
          </div>
        ) : null
      ) : (
      <div className="dental-cad-map-header">
        <span className="eyebrow">Tooth map</span>
        {onSurfaceModeChange ? (
          <div className="dental-cad-surface-toggle" role="group" aria-label="Map or table">
            <button
              type="button"
              className={surfaceMode === "map" ? "is-active" : ""}
              data-testid="dental-surface-map"
              aria-pressed={surfaceMode === "map"}
              onClick={() => onSurfaceModeChange("map")}
            >
              Map
            </button>
            <button
              type="button"
              className={surfaceMode === "table" ? "is-active" : ""}
              data-testid="dental-surface-table"
              aria-pressed={surfaceMode === "table"}
              onClick={() => onSurfaceModeChange("table")}
            >
              Table
            </button>
          </div>
        ) : null}
        {experienceMode === "doctor" ? (
          positional ? (
            <small data-testid="dental-map-presentation-note">
              Chart numbering · identity unresolved
            </small>
          ) : null
        ) : (
          <small>Technical tooth refs · empty slot ≠ missing tooth</small>
        )}
      </div>
      )}
      {blocked ? (
        <p data-testid="dental-map-unavailable">
          {experienceMode === "doctor"
            ? "Segmentation is unavailable for this case."
            : `Segmentation is ${kind.replaceAll("_", " ")}. This is not zero teeth.`}
        </p>
      ) : labels.length === 0 ? (
        <p>
          {experienceMode === "doctor"
            ? "No reviewed teeth are available for this arch yet."
            : "No persisted tooth instances."}
        </p>
      ) : surfaceMode === "table" ? (
        <ToothCadTable
          labels={labels}
          teeth={teeth}
          selectedKeys={selectedKeys}
          hoveredKey={hoveredKey}
          experienceMode={experienceMode}
          stagingMetrics={stagingMetrics}
          stageIndex={stageIndex}
          applianceIndicators={applianceIndicators}
          onApplianceIndicator={onApplianceIndicator}
          onSelect={onSelect}
          onHover={onHover}
        />
      ) : (
        <>
          <ArchTable
            label="Upper"
            entries={upper}
            selectedKeys={selectedKeys}
            hoveredKey={hoveredKey}
            hiddenToothRefs={hiddenToothRefs}
            experienceMode={experienceMode}
            teeth={teeth}
            compact={compact}
            onSelect={onSelect}
            onHover={onHover}
          />
          <ArchTable
            label="Lower"
            entries={lower}
            selectedKeys={selectedKeys}
            hoveredKey={hoveredKey}
            hiddenToothRefs={hiddenToothRefs}
            experienceMode={experienceMode}
            teeth={teeth}
            compact={compact}
            onSelect={onSelect}
            onHover={onHover}
          />
          {other.length > 0 ? (
            <ArchTable
              label="Arch not set"
              entries={other}
              selectedKeys={selectedKeys}
              hoveredKey={hoveredKey}
              hiddenToothRefs={hiddenToothRefs}
              experienceMode={experienceMode}
              teeth={teeth}
              compact={compact}
              onSelect={onSelect}
              onHover={onHover}
            />
          ) : null}
        </>
      )}
    </div>
  );
}

function ArchTable({
  label,
  entries,
  selectedKeys,
  hoveredKey,
  hiddenToothRefs,
  experienceMode,
  teeth,
  compact,
  onSelect,
  onHover,
}: {
  label: string;
  entries: readonly PresentationToothLabel[];
  selectedKeys: readonly string[];
  hoveredKey: string | null;
  hiddenToothRefs?: ReadonlySet<string>;
  experienceMode: "doctor" | "technical";
  teeth: readonly ReviewToothMesh[];
  compact: boolean;
  onSelect: (toothRef: string, additive: boolean) => void;
  onHover: (toothRef: string | null) => void;
}): JSX.Element {
  const byRef = new Map(teeth.map((t) => [t.toothRef ?? `instance:${t.instanceId}`, t]));
  return (
    <div className="dental-cad-arch" data-testid={`dental-cad-arch-${label.toLowerCase().replace(/\s+/g, "-")}`}>
      <span className="dental-cad-arch-label">{label}</span>
      <div className="dental-cad-slots" role="listbox" aria-label={`${label} teeth`} aria-multiselectable="true">
        {entries.length === 0 ? <small className="dental-cad-empty">None</small> : null}
        {entries.map((entry) => {
          const selected = selectedKeys.includes(entry.toothRef);
          const hovered = hoveredKey === entry.toothRef;
          const hidden = hiddenToothRefs?.has(entry.toothRef) ?? false;
          const tooth = byRef.get(entry.toothRef);
          const moved =
            tooth &&
            Math.hypot(
              tooth.movement?.translationX ?? 0,
              tooth.movement?.translationY ?? 0,
              tooth.movement?.translationZ ?? 0,
            ) > 0.01;
          const fullLabel =
            experienceMode === "technical" ? entry.technicalLabel : doctorModeToothLabel(entry);
          const display =
            experienceMode === "technical"
              ? entry.technicalLabel
              : compact
                ? dentalMapCellLabel(entry)
                : fullLabel;
          return (
            <button
              key={entry.toothRef}
              type="button"
              role="option"
              aria-selected={selected}
              className={[
                "dental-cad-slot",
                selected ? "is-selected" : "",
                hovered ? "is-hovered" : "",
                entry.unresolved ? "is-unresolved" : "",
                entry.fixture ? "is-fixture" : "",
                hidden ? "is-hidden" : "",
                moved ? "is-moved" : "",
                entry.numberingScheme === "positional" ? "is-presentation" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              data-testid={`dental-map-${entry.toothRef}`}
              data-tooth-ref={entry.toothRef}
              data-presentation-scheme={entry.numberingScheme}
              data-fixture={entry.fixture ? "true" : "false"}
              data-moved={moved ? "true" : "false"}
              title={
                experienceMode === "technical"
                  ? entry.technicalLabel
                  : entry.unresolved
                    ? `${fullLabel} · Needs review`
                    : fullLabel
              }
              onMouseEnter={() => onHover(entry.toothRef)}
              onFocus={() => onHover(entry.toothRef)}
              onClick={(event) => onSelect(entry.toothRef, event.shiftKey || event.metaKey || event.ctrlKey)}
            >
              <strong>{display}</strong>
              {entry.unresolved && experienceMode === "doctor" && !compact ? <em>·</em> : null}
              {tooth?.movement?.locked ? <i className="dental-cad-chip">L</i> : null}
            </button>
          );
        })}
      </div>
    </div>
  );
}
