/**
 * UX-9 — Compact Export + Reopen + Reverify decision desk.
 * One primary EXPORT CASE action. No second export pipeline.
 */

import { useState } from "react";
import type {
  FinalReviewDocument,
  ManufacturingDocument,
  ValidationDocument,
} from "@alignerstudio/contracts";
import {
  buildExportDeskSummary,
  type ExportAuditSnapshot,
  type ExportManifestSnapshot,
} from "./exportPresentation";

export interface ExportDeskProps {
  caseId?: string | null;
  arch?: string | null;
  stageIndex?: number | null;
  manufacturing?: ManufacturingDocument | null;
  validation?: ValidationDocument | null;
  finalReview?: FinalReviewDocument | null;
  lastManifest?: ExportManifestSnapshot | null;
  lastAudit?: ExportAuditSnapshot | null;
  preparing?: boolean;
  exportAvailable?: boolean;
  experienceMode: "doctor" | "technical";
  onExport: () => void;
  onReopen: () => void;
  onReverify: () => void;
  onReviewPackage?: () => void;
}

export function ExportDesk({
  caseId = null,
  arch = null,
  stageIndex = null,
  manufacturing = null,
  validation = null,
  finalReview = null,
  lastManifest = null,
  lastAudit = null,
  preparing = false,
  exportAvailable = true,
  experienceMode,
  onExport,
  onReopen,
  onReverify,
  onReviewPackage,
}: ExportDeskProps): JSX.Element {
  const [packageOpen, setPackageOpen] = useState(false);
  const summary = buildExportDeskSummary({
    caseId,
    arch,
    stageIndex,
    manufacturing,
    validation,
    finalReview,
    lastManifest,
    lastAudit,
    preparing,
    exportAvailable,
  });

  return (
    <section
      className={`export-desk is-${summary.status.toLowerCase()}`}
      data-testid="export-desk"
      data-status={summary.status}
    >
      <header className="export-desk-header">
        <span className="eyebrow">Export</span>
        <h2 data-testid="export-status">{summary.statusLabel}</h2>
        <p data-testid="export-headline">{summary.headline}</p>
        <p className="setup-tool-note" data-testid="export-honesty">
          {summary.honestyNote}
        </p>
      </header>

      <dl className="export-preflight" data-testid="export-preflight">
        <div>
          <dt>Case</dt>
          <dd>{summary.preflight.caseLabel}</dd>
        </div>
        <div>
          <dt>Approved / reviewed</dt>
          <dd data-testid="export-reviewed-version">{summary.preflight.approvedVersionLabel}</dd>
        </div>
        <div>
          <dt>Arch</dt>
          <dd>{summary.preflight.archLabel}</dd>
        </div>
        <div>
          <dt>Stage(s)</dt>
          <dd data-testid="export-stages">{summary.preflight.stagesLabel}</dd>
        </div>
        <div>
          <dt>Output</dt>
          <dd>{summary.preflight.outputLabel}</dd>
        </div>
        <div>
          <dt>Validation</dt>
          <dd data-testid="export-validation-state">{summary.preflight.validationLabel}</dd>
        </div>
      </dl>

      <div className="export-desk-actions" data-testid="export-desk-actions">
        <button
          type="button"
          className="secondary-button"
          data-testid="export-review-package"
          onClick={() => {
            setPackageOpen(true);
            onReviewPackage?.();
          }}
        >
          Review package
        </button>
        <button
          type="button"
          className="secondary-button"
          data-testid="export-case"
          disabled={!summary.canExport}
          onClick={onExport}
        >
          Export case
        </button>
      </div>

      <details
        className="export-package-summary"
        data-testid="export-package-summary"
        open={packageOpen || summary.hasPackage}
        onToggle={(event) => setPackageOpen((event.target as HTMLDetailsElement).open)}
      >
        <summary>Package summary</summary>
        <p data-testid="export-file-count">Files: {summary.packageSummary.fileCount || "—"}</p>
        {summary.packageSummary.filePaths.length ? (
          <ul data-testid="export-file-list">
            {summary.packageSummary.filePaths.slice(0, 8).map((path) => (
              <li key={path}>{path}</li>
            ))}
          </ul>
        ) : (
          <p className="setup-tool-note">File list appears after export.</p>
        )}
        <p data-testid="export-versions">
          Versions — plan {summary.packageSummary.versions.plan ?? "—"} · staging{" "}
          {summary.packageSummary.versions.staging ?? "—"} · validation{" "}
          {summary.packageSummary.versions.validation ?? "—"} · reviewed{" "}
          {summary.packageSummary.versions.reviewed ?? "—"}
        </p>
        <p data-testid="export-source-identity">
          Source identity: {summary.packageSummary.sourceIdentity}
        </p>
        <p data-testid="export-validation-snapshot">
          Validation snapshot: {summary.packageSummary.validationSnapshot}
        </p>
        <p data-testid="export-provenance">Provenance: {summary.packageSummary.provenanceLabel}</p>
        <details className="export-hashes-fold" data-testid="export-hashes-fold">
          <summary>Technical hashes</summary>
          {summary.packageSummary.technicalHashes.length ? (
            <ul>
              {summary.packageSummary.technicalHashes.map((item) => (
                <li key={`${item.label}-${item.value}`}>
                  <strong>{item.label}</strong>: {item.value}
                </li>
              ))}
            </ul>
          ) : (
            <p className="setup-tool-note">No hashes recorded yet.</p>
          )}
        </details>
      </details>

      <section className="export-reopen-block" data-testid="export-reopen-block">
        <span className="eyebrow">Re-open</span>
        <p>Re-open the exported case and check source, setup, staging, validation, artifacts, and manifest.</p>
        <button
          type="button"
          className="secondary-button"
          data-testid="export-reopen"
          disabled={!summary.canReopen}
          onClick={onReopen}
        >
          Re-open exported case
        </button>
        <ul className="export-reopen-checks" data-testid="export-reopen-checks">
          {summary.reverify.checks.map((check) => (
            <li key={check.id} data-testid={`export-check-${check.id}`}>
              <span>{check.label}</span>
              <span className={`export-check-chip is-${check.status.toLowerCase()}`}>
                {check.status}
              </span>
            </li>
          ))}
        </ul>
      </section>

      <section className="export-reverify-block" data-testid="export-reverify-block">
        <span className="eyebrow">Reverify</span>
        <dl>
          <div>
            <dt>Original export</dt>
            <dd data-testid="export-original">{summary.reverify.originalExport}</dd>
          </div>
          <div>
            <dt>Re-opened data</dt>
            <dd data-testid="export-reopened">{summary.reverify.reopenedData}</dd>
          </div>
          <div>
            <dt>Verification result</dt>
            <dd
              data-testid="export-reverify-result"
              data-result={summary.reverify.result}
              className={summary.reverify.blocked ? "is-blocked" : undefined}
            >
              {summary.reverify.resultLabel}
            </dd>
          </div>
        </dl>
        <button
          type="button"
          className="secondary-button"
          data-testid="export-reverify"
          disabled={!summary.canReverify}
          onClick={onReverify}
        >
          Verify round trip
        </button>
        {summary.reverify.blocked ? (
          <p className="export-blocked" data-testid="export-blocked">
            BLOCKED — mismatch detected. The exported artifact was not silently repaired.
          </p>
        ) : null}
      </section>

      <div
        className={`export-roundtrip-gate is-${summary.reverify.result.toLowerCase()}`}
        data-testid="export-roundtrip-gate"
        data-answer={summary.reverify.gateAnswer}
      >
        <strong>{summary.reverify.gateQuestion}</strong>
        <span data-testid="export-roundtrip-answer">{summary.reverify.gateAnswer}</span>
      </div>

      {experienceMode === "technical" ? (
        <p className="setup-tool-note" data-testid="export-technical-note">
          Uses existing export contracts, QC manifest, artifact/package records, and audit_verify.
          No second export pipeline.
        </p>
      ) : null}
    </section>
  );
}
