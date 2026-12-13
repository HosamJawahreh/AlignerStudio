/**
 * UX-7 — Compact doctor manufacturing / production desk.
 * Calm readiness surface. No fabricated manufacturing geometry.
 */

import type { ManufacturingDocument, ValidationDocument } from "@alignerstudio/contracts";
import type { ReviewBundle } from "../review/types";
import { doctorStatusLabel } from "./doctorTerminology";
import {
  activePreparation,
  buildProductionReviewSummary,
  thicknessDisplay,
  type ProductionItemId,
  type ProductionReviewSummary,
} from "./productionPresentation";

export interface ProductionDeskProps {
  caseId?: string | null;
  arch?: string | null;
  stageIndex?: number | null;
  manufacturing?: ManufacturingDocument | null;
  validation?: ValidationDocument | null;
  bundle?: ReviewBundle | null;
  experienceMode: "doctor" | "technical";
  selectedItemId: ProductionItemId | null;
  exportManifestOpen: boolean;
  onSelectItem: (id: ProductionItemId) => void;
  onToggleExportManifest: (open: boolean) => void;
  onExport: () => void;
  onPrepare?: () => void;
  onRecompute?: () => void;
}

export function ProductionDesk({
  caseId = null,
  arch = null,
  stageIndex = null,
  manufacturing = null,
  validation = null,
  bundle = null,
  experienceMode,
  selectedItemId,
  exportManifestOpen,
  onSelectItem,
  onToggleExportManifest,
  onExport,
  onPrepare,
  onRecompute,
}: ProductionDeskProps): JSX.Element {
  const summary = buildProductionReviewSummary({
    caseId,
    arch,
    stageIndex,
    manufacturing,
    validation,
    bundle,
  });
  const prep = activePreparation(manufacturing);
  const thickness = thicknessDisplay(prep);
  const selected =
    summary.items.find((item) => item.id === selectedItemId) ?? summary.items[0] ?? null;

  return (
    <section
      className={`production-desk is-${summary.status.toLowerCase()}`}
      data-testid="production-desk"
      data-headline={summary.headline}
    >
      <header className="production-desk-header">
        <span className="eyebrow">Production readiness</span>
        <h2 data-testid="production-headline">{summary.headline}</h2>
        <p className="setup-tool-note" data-testid="production-no-print-claim">
          Not printable certification. Not clinical approval. Manufacturing readiness stays review-only.
        </p>
      </header>

      {summary.stale ? (
        <div className="production-stale-banner" data-testid="production-stale-banner">
          <strong>Needs recompute</strong>
          <p>{summary.staleReason}</p>
          {onRecompute ? (
            <button
              type="button"
              className="secondary-button"
              data-testid="production-recompute"
              onClick={onRecompute}
            >
              Recompute preparation
            </button>
          ) : null}
        </div>
      ) : null}

      {summary.reasons.length > 0 ? (
        <ul className="production-reason-list" data-testid="production-reasons">
          {summary.reasons.slice(0, 6).map((reason) => (
            <li key={reason.id}>
              <button
                type="button"
                data-testid={`production-reason-${reason.id}`}
                onClick={() => onSelectItem(reason.focus)}
              >
                {reason.text}
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="setup-tool-note" data-testid="production-reasons-clear">
          Prerequisites are recorded for manufacturing review.
        </p>
      )}

      <ul className="production-readiness-list" data-testid="production-readiness-list">
        {summary.items.map((row) => (
          <li key={row.id} className={selected?.id === row.id ? "is-selected" : ""}>
            <button
              type="button"
              className="production-readiness-button"
              data-testid={`production-item-${row.id}`}
              onClick={() => onSelectItem(row.id)}
            >
              <strong>{row.label}</strong>
              <span className={`production-status-chip is-${row.status.toLowerCase()}`}>
                {row.statusLabel}
              </span>
              <small>{row.detail}</small>
            </button>
          </li>
        ))}
      </ul>

      {selected ? (
        <div className="production-item-context" data-testid="production-item-context">
          <span className="eyebrow">{selected.label}</span>
          <strong data-testid="production-context-status">{selected.statusLabel}</strong>
          <p data-testid="production-context-detail">{selected.detail}</p>
          {selected.id === "trim" && summary.overlays.trimline === "unavailable" ? (
            <p className="setup-tool-note" data-testid="production-trim-unavailable">
              Trimline unavailable for this case
            </p>
          ) : null}
          {selected.id === "shell" && summary.overlays.shell === "unavailable" ? (
            <p className="setup-tool-note" data-testid="production-shell-unavailable">
              Shell generation unavailable
            </p>
          ) : null}
          {selected.id === "shell" || selected.id === "trim" ? (
            <OverlayHonesty summary={summary} />
          ) : null}
        </div>
      ) : null}

      <div className="production-secondary-metrics" data-testid="production-secondary-metrics">
        <small data-testid="production-thickness">{thickness.label}{thickness.available ? `: ${thickness.value}` : ""}</small>
        <small data-testid="production-undercut">
          Undercut:{" "}
          {summary.overlays.undercut === "available" ? "Computed" : "Not available for this case"}
        </small>
        <small data-testid="production-insertion">
          Insertion:{" "}
          {prep?.insertion_direction?.state &&
          prep.insertion_direction.state !== "NOT_AVAILABLE"
            ? "Recorded"
            : "Not available for this case"}
        </small>
      </div>

      <section className="production-export-preview" data-testid="production-export-preview">
        <span className="eyebrow">Export preview</span>
        <dl>
          <div>
            <dt>Case</dt>
            <dd>{summary.exportPreview.caseLabel}</dd>
          </div>
          <div>
            <dt>Stage</dt>
            <dd>{summary.exportPreview.stageLabel}</dd>
          </div>
          <div>
            <dt>Arch</dt>
            <dd>{summary.exportPreview.archLabel}</dd>
          </div>
          <div>
            <dt>Geometry</dt>
            <dd>{summary.exportPreview.geometryLabel}</dd>
          </div>
          <div>
            <dt>Validation</dt>
            <dd>{summary.exportPreview.validationLabel}</dd>
          </div>
          <div>
            <dt>Format</dt>
            <dd>{summary.exportPreview.formatLabel}</dd>
          </div>
        </dl>
        <div className="production-desk-actions">
          {onPrepare ? (
            <button
              type="button"
              className="secondary-button"
              data-testid="production-prepare"
              onClick={onPrepare}
            >
              Record preparation
            </button>
          ) : null}
          <button
            type="button"
            className="secondary-button"
            data-testid="production-export"
            onClick={onExport}
          >
            Review export
          </button>
        </div>
        <details
          className="production-manifest-fold"
          data-testid="production-manifest-fold"
          open={exportManifestOpen && experienceMode === "technical"}
          onToggle={(event) => onToggleExportManifest((event.target as HTMLDetailsElement).open)}
        >
          <summary>Technical manifest</summary>
          <ManifestBody summary={summary} experienceMode={experienceMode} />
        </details>
      </section>
    </section>
  );
}

function OverlayHonesty({ summary }: { summary: ProductionReviewSummary }): JSX.Element {
  return (
    <ul className="production-overlay-honesty" data-testid="production-overlay-honesty">
      <li>Trim overlay: {summary.overlays.trimline}</li>
      <li>Shell overlay: {summary.overlays.shell}</li>
      <li>Undercut overlay: {summary.overlays.undercut}</li>
      <li>Attachment geometry: {summary.overlays.attachments}</li>
    </ul>
  );
}

function ManifestBody({
  summary,
  experienceMode,
}: {
  summary: ProductionReviewSummary;
  experienceMode: "doctor" | "technical";
}): JSX.Element {
  const m = summary.technicalManifest;
  return (
    <div data-testid="production-manifest-body">
      <p>Freshness: {m.freshness}</p>
      <p>Preparation readiness: {doctorStatusLabel(m.readiness)}</p>
      {experienceMode === "technical" ? (
        <>
          <p>shell_generated: {String(m.shellGenerated)}</p>
          <p>trimline_generated: {String(m.trimlineGenerated)}</p>
          <p>undercut_computed: {String(m.undercutComputed)}</p>
          <p>manufacturing_ready: {String(m.manufacturingReady)}</p>
          <p>manufacturable: {String(m.manufacturable)}</p>
          <p>clinically_approved: {String(m.clinicallyApproved)}</p>
          <p>method: {m.method ?? "—"}</p>
        </>
      ) : (
        <p className="setup-tool-note">
          Shell / trim / undercut remain unavailable unless genuinely computed. Open Details for full
          manifest fields.
        </p>
      )}
    </div>
  );
}
