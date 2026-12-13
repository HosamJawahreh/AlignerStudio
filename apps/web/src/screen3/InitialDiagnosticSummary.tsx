import { archIdentityDerived, type CaseToothIdentity } from "../workspace/toothIdentity";
import type { PlanDocument } from "./types";

interface InitialDiagnosticSummaryProps {
  plan: PlanDocument | null;
  identity: CaseToothIdentity | null;
  editable: boolean;
}

const PROVISIONAL_METRICS = [
  ["Molar Class", "Class II div 1 · provisional mock"],
  ["Canine Class", "Class II · provisional mock"],
  ["Overjet", "Increased · provisional mock"],
  ["Overbite", "Normal · provisional mock"],
  ["Bolton Ratio", "Decreased · provisional mock"],
] as const;

export function InitialDiagnosticSummary({
  plan,
  identity,
  editable,
}: InitialDiagnosticSummaryProps): JSX.Element {
  const missingCandidates = (["upper", "lower"] as const).flatMap((arch) => {
    const result = identity?.byArch[arch];
    if (!result || !archIdentityDerived(result, arch)) return [];
    return (result.missing_candidates ?? []).map((candidate) => ({ arch, candidate }));
  });
  const identityReviews = (["upper", "lower"] as const).flatMap((arch) => {
    const result = identity?.byArch[arch];
    if (!result || !archIdentityDerived(result, arch)) return [];
    return (result.records ?? [])
      .filter((record) => record.identity_state !== "verified")
      .map((record) => ({ arch, record }));
  });
  const assignedFdi = (plan?.teeth ?? [])
    .map((tooth) => tooth.accepted_fdi)
    .filter((fdi): fdi is number => fdi != null)
    .sort((a, b) => a - b);

  return (
    <section
      className="s3-diagnostic-summary"
      data-testid="screen3-initial-diagnostics"
      data-provenance="generated"
      data-fixture="true"
    >
      <h2>Initial Diagnostic Summary</h2>
      <p className="cad-tool-status">
        PROVISIONAL MOCK · Generated reference values only; not patient measurements or clinical
        recommendations.
      </p>
      <dl>
        {PROVISIONAL_METRICS.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
        <div>
          <dt>FDI assignments</dt>
          <dd data-testid="screen3-diagnostic-fdi">
            {assignedFdi.length > 0 ? assignedFdi.join(", ") : "Not accepted for this plan"}
          </dd>
        </div>
        <div>
          <dt>Missing teeth</dt>
          <dd>
            {missingCandidates.length > 0 ? (
              <ul data-testid="screen3-diagnostic-missing">
                {missingCandidates.map(({ arch, candidate }) => (
                  <li key={`${arch}-${candidate.fdi_candidate}`}>
                    {arch} FDI {candidate.fdi_candidate}:{" "}
                    {candidate.status === "duplicate_or_ambiguous"
                      ? "ambiguous identity"
                      : candidate.status.replaceAll("_", " ")}{" "}
                    · review required
                  </li>
                ))}
              </ul>
            ) : (
              <span data-testid="screen3-diagnostic-missing-unavailable">
                No persisted missing-tooth candidates available.
              </span>
            )}
          </dd>
        </div>
        <div>
          <dt>Identity review</dt>
          <dd>
            {identityReviews.length > 0 ? (
              <ul data-testid="screen3-diagnostic-identity-review">
                {identityReviews.map(({ arch, record }) => (
                  <li key={`${arch}-${record.tooth_instance_id}`}>
                    {arch} {record.tooth_instance_id}:{" "}
                    {record.fdi_candidate == null ? "FDI unassigned" : `FDI ${record.fdi_candidate}`}{" "}
                    · review required{record.reasons?.length ? ` · ${record.reasons.join("; ")}` : ""}
                  </li>
                ))}
              </ul>
            ) : (
              <span data-testid="screen3-diagnostic-identity-review-unavailable">
                No persisted identity review flags are available.
              </span>
            )}
          </dd>
        </div>
      </dl>
      <p data-testid="screen3-initial-plan-edit-state">
        {plan?.teeth.length ?? 0} plan teeth ·{" "}
        {editable ? "editable in Movement" : "read-only"}
      </p>
    </section>
  );
}
