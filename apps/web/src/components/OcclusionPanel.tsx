import { useState } from "react";
import type { OcclusionDocument } from "@alignerstudio/contracts";

interface OcclusionAction {
  action: string;
  actor_role?: string;
  comment?: string;
  finding?: string;
  review_state?: string;
  bite_source_id?: string;
  source_hash?: string;
  method?: string;
  method_version?: string;
  evaluate_against?: string;
  stage_index?: number;
}

interface OcclusionPanelProps {
  document?: OcclusionDocument | null;
  onAction: (request: OcclusionAction) => void;
}

function versionText(
  versions: Record<string, { version?: number } | null> | undefined,
): string {
  if (!versions) return "not recorded";
  return (["upper", "lower"] as const)
    .map((arch) => {
      const version = versions[arch]?.version;
      return `${arch} ${version ?? "none"}`;
    })
    .join(", ");
}

export function OcclusionPanel({ document, onAction }: OcclusionPanelProps) {
  const [sourceId, setSourceId] = useState("");
  const [sourceHash, setSourceHash] = useState("");
  const [comment, setComment] = useState("");
  const [finding, setFinding] = useState("");
  const registration = document?.registration;
  const contacts = document?.contacts;
  const clearance = document?.clearance;
  const biteRecorded = Boolean(registration?.original_bite_source);
  const biteReason = biteRecorded
    ? "A bite source reference is stored."
    : registration?.reason ||
      "No bite registration is stored. A second arch is not a bite.";
  const contactReason =
    contacts?.reason ||
    "Occlusion has not been evaluated. A single arch does not create a bite.";
  const findings = document?.validation_findings ?? [];
  const stale = document?.stale === true || document?.freshness === "stale";

  return (
    <section className="analysis-section" data-testid="occlusion-panel">
      <h3 className="eyebrow">Occlusion</h3>
      <p data-testid="occlusion-bite">
        Bite data {biteRecorded ? "recorded" : "unavailable"}. {biteReason}
      </p>
      <p data-testid="occlusion-registration">
        Registration {registration?.availability?.replaceAll("_", " ") ?? "unavailable"}
        {registration?.review_state ? ` · ${registration.review_state.replaceAll("_", " ")}` : ""}
        {registration?.method ? ` · ${registration.method}` : ""}
      </p>
      <p data-testid="occlusion-arches">
        Upper {document?.record?.upper_source ? "present" : "missing"}. Lower{" "}
        {document?.record?.lower_source ? "present" : "missing"}.
      </p>
      <p data-testid="occlusion-contacts">
        Contact {contacts?.availability?.replaceAll("_", " ") ?? "unavailable"}. {contactReason}
      </p>
      <p data-testid="occlusion-clearance">
        Clearance{" "}
        {stale
          ? "unavailable"
          : String(clearance?.inter_arch_clearance ?? clearance?.availability ?? "unavailable").replaceAll(
              "_",
              " ",
            )}
        . {stale ? document?.stale_reason || clearance?.reason : clearance?.reason}
      </p>
      <p data-testid="occlusion-evaluation">
        Evaluated against {document?.evaluation?.evaluated_against ?? "not recorded"}
        {document?.evaluation?.stage_index != null
          ? ` · stage ${document.evaluation.stage_index}`
          : ""}
        . Setup {versionText(document?.evaluation?.setup_versions)}. Staging{" "}
        {versionText(document?.evaluation?.staging_versions)}.
      </p>
      <p data-testid="occlusion-findings">
        {findings.length ? findings.join(", ") : "No validation findings"}
      </p>
      <p data-testid="occlusion-provenance">
        {document?.record?.provenance?.method ?? "provenance not recorded"} ·{" "}
        {document?.record?.author_role ?? "author not recorded"}
      </p>
      <p data-testid="occlusion-review">
        Review {document?.review?.state ?? "not_available"}. Clinical verification{" "}
        {document?.review?.clinical_verification ? "recorded" : "false"}.
      </p>
      <p data-testid="occlusion-class">
        Clinical class {document?.arch_relationship?.class_i_ii_iii ?? "NOT_AVAILABLE"}.
        Geometric contact is not a clinical occlusal diagnosis.
      </p>
      <p data-testid="occlusion-stale">
        {stale
          ? `Previous geometric results are stale and are not the current occlusion. ${
              document?.computed_results?.length ?? 0
            } stored result(s) remain unchanged.`
          : "No stale occlusion result is being reused."}
      </p>
      <p data-testid="occlusion-analysis">
        Overjet {document?.analysis?.overjet?.availability ?? "NOT_AVAILABLE"}. Overbite{" "}
        {document?.analysis?.overbite?.availability ?? "NOT_AVAILABLE"}.{" "}
        {document?.analysis?.overjet?.reason}
      </p>
      <button
        type="button"
        data-testid="occlusion-evaluate"
        onClick={() => onAction({ action: "evaluate", actor_role: "doctor" })}
      >
        Evaluate occlusion
      </button>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (!sourceHash.trim()) return;
          onAction({
            action: "register_bite",
            actor_role: "doctor",
            bite_source_id: sourceId.trim() || undefined,
            source_hash: sourceHash.trim(),
            method: "bite_scan_reference",
            method_version: "v1",
          });
        }}
      >
        <label>
          Bite source
          <input
            data-testid="occlusion-bite-source"
            value={sourceId}
            onChange={(event) => setSourceId(event.target.value)}
          />
        </label>
        <label>
          Bite hash
          <input
            data-testid="occlusion-bite-hash"
            value={sourceHash}
            onChange={(event) => setSourceHash(event.target.value)}
          />
        </label>
        <button type="submit" data-testid="occlusion-register-bite">
          Record bite reference
        </button>
      </form>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onAction({
            action: "review",
            actor_role: "doctor",
            review_state: "accepted_for_review",
            comment,
            finding,
          });
        }}
      >
        <label>
          Comment
          <input
            data-testid="occlusion-review-comment"
            value={comment}
            onChange={(event) => setComment(event.target.value)}
          />
        </label>
        <label>
          Finding
          <input
            data-testid="occlusion-review-finding"
            value={finding}
            onChange={(event) => setFinding(event.target.value)}
          />
        </label>
        <button type="submit" data-testid="occlusion-accept-review">
          Accept for review
        </button>
      </form>
    </section>
  );
}
