import type { IntakeArtifact } from "@alignerstudio/contracts";
import { shortHash } from "../intake/scanQuality";

interface ScanSourceSummaryProps {
  arch: "upper" | "lower";
  intake: IntakeArtifact;
}

/** Visible source versus prepared geometry. Preparation controls stay in file details. */
export function ScanSourceSummary({ arch, intake }: ScanSourceSummaryProps): JSX.Element {
  const rows = intake.quality_report?.rows ?? [];
  const active = intake.preparation?.active;
  const latest = intake.preparation?.versions?.at(-1);
  const preparedHash = active?.output_sha256;
  const geometryClass = active?.geometry_class ?? active?.truth_state ?? "NOT_AVAILABLE";
  return (
    <div className="scan-source-summary" data-testid={`${arch}-source-summary`}>
      <p data-testid={`${arch}-original-source`}>
        ORIGINAL SOURCE · {intake.truth_state ?? "COMPUTED"} · {shortHash(intake.sha256)} · arch{" "}
        {intake.arch?.truth ?? "USER_PROVIDED"} · clinical readiness is not established
      </p>
      <p data-testid={`${arch}-prepared-geometry`}>
        {preparedHash
          ? `PREPARED / DERIVED GEOMETRY · ${geometryClass} · ${shortHash(preparedHash)} · source ${shortHash(active?.source_sha256 ?? intake.sha256)}`
          : "PREPARED / DERIVED GEOMETRY · NOT_AVAILABLE"}
      </p>
      {latest?.algorithm ? (
        <p data-testid={`${arch}-preparation-provenance`}>
          {latest.operation ?? "preparation"} · {latest.algorithm}
          {latest.library_version ? ` ${latest.library_version}` : ""} ·{" "}
          {latest.truth_state ?? geometryClass}
          {latest.job_id ? ` · job ${shortHash(latest.job_id)}` : ""}
        </p>
      ) : null}
      {intake.replaced_source_sha256 ? (
        <p>A previous source was kept and marked superseded.</p>
      ) : null}
      <ul data-testid={`${arch}-quality-report`}>
        {rows.length === 0 ? (
          <li>Mesh quality · NOT_AVAILABLE</li>
        ) : (
          rows.map((row) => (
            <li key={row.name}>
              {row.label}: {row.state}. {row.detail}
            </li>
          ))
        )}
      </ul>
    </div>
  );
}
