import type {
  ManufacturingDocument,
  ManufacturingPackage,
  ManufacturingPreparation,
  ManufacturingVerification,
} from "@alignerstudio/contracts";

interface ManufacturingRequest {
  action?: string;
  actor_role?: string;
  arch?: string;
  stage_index?: number;
  artifact_ids?: string[];
  package_id?: string;
}

interface ManufacturingPrepPanelProps {
  document?: ManufacturingDocument | null;
  onAction: (request: ManufacturingRequest) => void;
}

function activePreparation(document?: ManufacturingDocument | null): ManufacturingPreparation | null {
  const rows = document?.preparations ?? [];
  return rows.find((item) => item.preparation_id === document?.active_preparation_id) ?? rows.at(-1) ?? null;
}

function activeArtifact(document?: ManufacturingDocument | null) {
  const rows = document?.artifacts ?? [];
  return rows.find((item) => item.artifact_id === document?.active_artifact_id) ?? rows.at(-1) ?? null;
}

function activeExport(document?: ManufacturingDocument | null) {
  const rows = document?.exports ?? [];
  return rows.find((item) => item.export_id === document?.active_export_id) ?? rows.at(-1) ?? null;
}

function activeVerification(document?: ManufacturingDocument | null): ManufacturingVerification | null {
  const rows = document?.verifications ?? [];
  return rows.find((item) => item.verification_id === document?.active_verification_id) ?? rows.at(-1) ?? null;
}

function activePackage(document?: ManufacturingDocument | null): ManufacturingPackage | null {
  const rows = document?.packages ?? [];
  return rows.find((item) => item.package_id === document?.active_package_id) ?? rows.at(-1) ?? null;
}

function line(label: string, state?: string, detail?: string): string {
  return `${label}: ${state ?? "NOT_AVAILABLE"}${detail ? `. ${detail}` : ""}`;
}

export function ManufacturingPrepPanel({ document, onAction }: ManufacturingPrepPanelProps) {
  const preparation = activePreparation(document);
  const artifact = activeArtifact(document);
  const exported = activeExport(document);
  const verification = activeVerification(document);
  const packaged = activePackage(document);
  const packageVerification =
    document?.package_verifications?.find(
      (item) => item.package_verification_id === document?.active_package_verification_id,
    ) ?? document?.package_verifications?.at(-1) ?? null;
  const stale = document?.freshness === "stale";
  const packageStale = document?.package_freshness === "stale";
  const readiness = stale ? "STALE" : artifact?.readiness ?? preparation?.readiness ?? "NOT_AVAILABLE";
  const qcBlocked = artifact?.qc?.filter((item) => item.state === "invalid").length ?? 0;
  const blockingFindings =
    verification?.findings?.filter((item) => item.blocks && item.state !== "match").length ?? 0;
  const hashComparison = !verification?.reopened_hash
    ? "NOT_AVAILABLE"
    : verification.reopened_hash === verification.export_hash
      ? "MATCH"
      : "MISMATCH";
  const packageReadiness = packageStale ? "BLOCKED" : packaged?.readiness ?? "NOT_AVAILABLE";
  const packageFindings =
    packaged?.manifest?.findings?.filter((item) => item.blocks).length ?? 0;
  const integrity = packageVerification?.verification_state ?? "NOT_AVAILABLE";
  const stages = packaged?.manifest?.stages?.length ? packaged.manifest.stages.join(", ") : "none";

  return (
    <section className="analysis-section" data-testid="manufacturing-prep-panel">
      <h3 className="eyebrow">Manufacturing preparation</h3>
      <p data-testid="manufacturing-readiness">
        Readiness: {readiness}. This does not mean the case is manufacturable.
      </p>
      <p data-testid="manufacturing-stage">Selected stage: {preparation?.selected_stage ?? "none"}</p>
      <p data-testid="manufacturing-trimline">
        {line("Trimline", preparation?.trimline?.state, preparation?.trimline?.reason)}
      </p>
      <p data-testid="manufacturing-shell">
        {line("Shell", preparation?.shell?.state, preparation?.shell?.message)}
      </p>
      <p data-testid="manufacturing-thickness">
        {line("Thickness", preparation?.thickness?.state, preparation?.thickness?.reason)}
      </p>
      <p data-testid="manufacturing-undercut">
        {line("Undercut", preparation?.undercut?.state, preparation?.undercut?.reason)}
      </p>
      <p data-testid="manufacturing-insertion">
        {line("Insertion direction", preparation?.insertion_direction?.state, preparation?.insertion_direction?.reason)}
      </p>
      <p data-testid="manufacturing-attachments">
        {line("Attachments", preparation?.attachment_integration?.state, preparation?.attachment_integration?.reason)}
      </p>
      <p data-testid="manufacturing-provenance">
        Version {preparation?.version ?? "none"} · {preparation?.provenance?.method ?? "not recorded"} ·{" "}
        {stale ? document?.stale_reason : "Current preparation"}
      </p>
      <p data-testid="manufacturing-claim">Manufacturable {artifact?.manufacturable || preparation?.manufacturable ? "claimed" : "false"}.</p>
      <p data-testid="manufacturing-artifact">
        Artifact {artifact?.version ?? "none"} · {artifact?.geometry_type ?? "NOT_AVAILABLE"} ·{" "}
        {artifact?.manufacturing_approved ? "approved" : "not approved"}
      </p>
      <p data-testid="manufacturing-qc">QC blocking findings: {qcBlocked}.</p>
      <p data-testid="manufacturing-export">
        Export {exported?.format ?? "NOT_AVAILABLE"}. Printer compatibility{" "}
        {exported?.printer_compatibility ?? "NOT_AVAILABLE"}.
      </p>
      <p data-testid="manufacturing-reopen">
        Reopen {verification ? "recorded" : "NOT_AVAILABLE"}. The stored export is left unchanged.
      </p>
      <p data-testid="manufacturing-verification">
        Verification {verification?.verification_state ?? "NOT_AVAILABLE"}.
      </p>
      <p data-testid="manufacturing-hash">Hash comparison: {hashComparison}.</p>
      <p data-testid="manufacturing-verification-findings">Blocking findings: {blockingFindings}.</p>
      <p data-testid="manufacturing-package">
        Package {packaged?.version ?? "none"} · {packaged?.package_kind ?? "NOT_AVAILABLE"}. Exportable does not
        mean clinically approved.
      </p>
      <p data-testid="manufacturing-package-readiness">
        Package readiness: {packageReadiness}
        {packageStale ? ". Regeneration required." : "."}
      </p>
      <p data-testid="manufacturing-package-integrity">
        Manifest integrity: {integrity}. Printer compatibility {packaged?.printer_compatibility ?? "NOT_AVAILABLE"}.
      </p>
      <p data-testid="manufacturing-package-findings">Package blocking findings: {packageFindings}.</p>
      <p data-testid="manufacturing-package-stages">Selected stages: {stages}.</p>
      <button type="button" onClick={() => onAction({ action: "prepare", actor_role: "doctor" })}>
        Record preparation
      </button>
      <button type="button" onClick={() => onAction({ action: "create_artifact", actor_role: "doctor" })}>
        Build manufacturing geometry
      </button>
      <button type="button" onClick={() => onAction({ action: "export", actor_role: "doctor" })}>
        Export manufacturing geometry
      </button>
      <button type="button" onClick={() => onAction({ action: "reverify", actor_role: "doctor" })}>
        Verify export integrity
      </button>
      <button
        type="button"
        onClick={() =>
          onAction({
            action: "create_package",
            actor_role: "doctor",
            artifact_ids: artifact?.artifact_id ? [artifact.artifact_id] : [],
          })
        }
      >
        Prepare production package
      </button>
      <button type="button" onClick={() => onAction({ action: "inspect_package", actor_role: "doctor" })}>
        Inspect package readiness
      </button>
      <button type="button" onClick={() => onAction({ action: "export_package", actor_role: "doctor" })}>
        Export production package
      </button>
      <button type="button" onClick={() => onAction({ action: "verify_package", actor_role: "doctor" })}>
        Verify package integrity
      </button>
    </section>
  );
}
