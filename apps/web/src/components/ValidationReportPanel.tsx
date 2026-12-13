import type { ValidationDocument, ValidationFinding } from "@alignerstudio/contracts";

interface ValidationAction {
  action: string;
  actor_role?: string;
  finding_id?: string;
  review_state?: string;
  comment?: string;
}

interface ValidationReportPanelProps {
  document?: ValidationDocument | null;
  onAction: (request: ValidationAction) => void;
}

function activeReport(document?: ValidationDocument | null) {
  const reports = document?.reports ?? [];
  return reports.find((item) => item.validation_id === document?.active_report_id) ?? reports.at(-1) ?? null;
}

function titles(findings: ValidationFinding[], predicate: (finding: ValidationFinding) => boolean): string {
  const rows = findings.filter(predicate);
  if (!rows.length) return "None";
  return rows
    .slice(0, 4)
    .map((finding) => {
      const arch = finding.affected?.arch ? ` (${finding.affected.arch})` : "";
      return `${finding.title ?? finding.rule_id}${arch}`;
    })
    .join(" · ");
}

export function ValidationReportPanel({ document, onAction }: ValidationReportPanelProps) {
  const report = activeReport(document);
  const findings = report?.findings ?? [];
  const stale = document?.freshness === "stale";
  const technical = stale ? "STALE" : report?.technical_state ?? "NOT_AVAILABLE";

  return (
    <section className="analysis-section" data-testid="validation-report-panel">
      <h3 className="eyebrow">Technical validation</h3>
      <p data-testid="validation-status">
        {technical}. This report does not approve the case clinically.
      </p>
      <p data-testid="validation-stale">
        {stale
          ? document?.stale_reason || "Stored validation is stale."
          : "The stored report matches the records it was run against."}
      </p>
      <p data-testid="validation-domains">
        {report
          ? Object.entries(report.domains ?? {})
              .map(([domain, value]) => `${domain} ${value.state ?? "NOT_AVAILABLE"}`)
              .join(" · ")
          : "Validation has not been run."}
      </p>
      <p data-testid="validation-blocking">
        Blocking: {titles(findings, (finding) => finding.blocking === true)}
      </p>
      <p data-testid="validation-review">
        Review:{" "}
        {titles(findings, (finding) => finding.state === "requires_review" || finding.state === "stale")}
      </p>
      <p data-testid="validation-unavailable">
        Unavailable: {titles(findings, (finding) => finding.state === "not_available")}
      </p>
      <p data-testid="validation-hint">
        {findings.find((finding) => finding.blocking)?.remediation ||
          findings[0]?.remediation ||
          "Run validation to record what can and cannot be checked."}
      </p>
      <p data-testid="validation-version">
        Version {report?.version ?? "none"} · {report?.provenance?.method ?? "provenance not recorded"}{" "}
        {report?.provenance?.method_version ?? ""}
      </p>
      <p data-testid="validation-manufacturing">
        Manufacturing prerequisites {report?.manufacturing?.state ?? "NOT_AVAILABLE"}. Manufacturable{" "}
        {report?.manufacturing?.manufacturable ? "claimed" : "false"}.
      </p>
      <button
        type="button"
        data-testid="validation-evaluate"
        onClick={() => onAction({ action: "evaluate", actor_role: "doctor" })}
      >
        Run validation
      </button>
      {findings[0]?.finding_id ? (
        <button
          type="button"
          data-testid="validation-acknowledge"
          onClick={() =>
            onAction({
              action: "acknowledge",
              actor_role: "doctor",
              finding_id: findings[0]?.finding_id,
              review_state: "acknowledged",
              comment: "Seen by the doctor",
            })
          }
        >
          Acknowledge first finding
        </button>
      ) : null}
    </section>
  );
}
