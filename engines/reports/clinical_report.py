"""Read-only, revision-bound clinical report contract for Screen 3 treatment sessions."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}")
REPORT_SCHEMA = "alignerstudio-clinical-report/1"
REPORT_VERSION = "1.0"


class ClinicalReportError(ValueError):
    def __init__(self, code: str, **details: Any) -> None:
        super().__init__(code)
        self.code = code
        self.details = details


def _sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_clinical_report(
    *,
    case_id: str,
    session_id: str,
    expected_version_id: str,
    head_version_id: str,
    session_status: str,
    generated_at: str,
    source: Mapping[str, Any],
    staging: Mapping[str, Any],
    head_staging: Mapping[str, Any] | None,
    tooth_statuses: Sequence[Mapping[str, Any]],
    absent_teeth: Sequence[Mapping[str, Any]],
    extraction_context: Mapping[str, Any],
    clinical_review: Mapping[str, Any],
    teeth: Sequence[Mapping[str, Any]],
    export_decision: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not _SHA256.fullmatch(session_id) or not _SHA256.fullmatch(expected_version_id):
        raise ClinicalReportError("report_revision_invalid")
    if expected_version_id != head_version_id:
        raise ClinicalReportError("report_source_revision_mismatch")
    if session_status != "ACTIVE":
        raise ClinicalReportError("report_source_stale", session_status=session_status)
    if staging.get("version_id") != expected_version_id:
        raise ClinicalReportError("report_staging_revision_mismatch")
    if head_staging is None or staging.get("staging_id") != head_staging.get("staging_id"):
        raise ClinicalReportError("report_staging_inconsistent")

    reviewed_ids = set()
    current_review = clinical_review.get("current_review")
    if isinstance(current_review, Mapping):
        reviewed_ids.update(current_review.get("reviewed_finding_ids") or [])

    findings: list[dict[str, Any]] = []
    for item in clinical_review.get("automated_findings") or []:
        if not isinstance(item, Mapping):
            continue
        kind = item.get("kind")
        if kind not in {"collision", "contact", "proximity"}:
            continue
        finding_id = item.get("finding_id")
        findings.append(
            {
                "finding_id": finding_id,
                "kind": kind,
                "stage_id": item.get("stage_id"),
                "stage_index": item.get("stage_index"),
                "tooth_a": item.get("tooth_a"),
                "tooth_b": item.get("tooth_b"),
                "measurement_mm": item.get("measurement_mm"),
                "source": "automated_validation",
                "doctor_review_status": (
                    "REVIEWED" if finding_id in reviewed_ids else "NOT_REVIEWED"
                ),
                "explicit_clinical_acceptance": False,
            }
        )

    tooth_report = []
    for status in sorted(tooth_statuses, key=lambda item: item.get("fdi_number", 0)):
        tooth_report.append(
            {
                "fdi_number": status.get("fdi_number"),
                "status": status.get("status"),
                "identity_source": status.get("identity_source"),
                "geometry_present": status.get("geometry_present"),
                "doctor_confirmed": status.get("status") != "EXISTING",
                "provenance": status.get("provenance"),
                "author": status.get("author"),
                "source_revision_id": status.get("revision_id"),
            }
        )
    absent_report = []
    for status in sorted(absent_teeth, key=lambda item: item.get("fdi_number", 0)):
        absent_report.append(
            {
                "fdi_number": status.get("fdi_number"),
                "status": "MISSING",
                "identity_source": status.get("identity_source"),
                "geometry_present": False,
                "doctor_confirmed": status.get("doctor_confirmed") is True,
                "provenance": status.get("provenance"),
                "author": status.get("author"),
                "source_revision_id": status.get("revision_id"),
            }
        )

    movement = []
    for tooth in teeth:
        pose = tooth.get("pose") if isinstance(tooth, Mapping) else None
        movement.append(
            {
                "tooth_ref": tooth.get("tooth_ref"),
                "accepted_fdi": tooth.get("accepted_fdi"),
                "role": tooth.get("role"),
                "dofs": tooth.get("dofs"),
                "dofs_state": tooth.get("dofs_state"),
                "dofs_are_derived": tooth.get("dofs_are_derived") is True,
                "timing_window": tooth.get("timing_window"),
                "crown_binding_sha256": tooth.get("crown_binding_sha256"),
                "pose": pose,
            }
        )

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "report_version": REPORT_VERSION,
        "provenance": "generated",
        "case_id": case_id,
        "session_id": session_id,
        "generated_at": generated_at,
        "source_revision_id": expected_version_id,
        "session_status": session_status,
        "report_status": "CURRENT_GENERATED_NOT_CLINICALLY_APPROVED",
        "clinical_acceptance": False,
        "clinical_approval": {
            "approved": False,
            "state": "NOT_APPROVED",
            "mechanism": "No report-approval record exists; D2 doctor findings review is reported only as evidence of review.",
        },
        "source": {
            "acceptance_kind": source.get("acceptance_kind"),
            "review_sha256": source.get("review_sha256"),
            "arch_frame_ids": source.get("arch_frame_ids"),
            "bindings": source.get("bindings"),
            "declared_units": source.get("declared_units"),
            "clinically_verified": False,
        },
        "tooth_status": tooth_report,
        "missing_teeth": absent_report,
        "planned_extractions": [
            item for item in tooth_report if item["status"] == "PLANNED_EXTRACTION"
        ],
        "treatment_stages": {
            "state": "AVAILABLE",
            "staging_id": staging.get("staging_id"),
            "revision_id": staging.get("version_id"),
            "session_id": staging.get("session_id"),
            "algorithm": staging.get("algorithm"),
            "truth_label": staging.get("truth_label", "PROPOSED"),
            "pose_set_hash": staging.get("pose_set_hash"),
            "stage_count": staging.get("stage_count"),
            "stages": staging.get("stages", []),
            "movement": movement,
            "clinically_verified": False,
        },
        "clinical_findings": {
            "review_state": clinical_review.get("state"),
            "doctor_reviewed_finding_ids": sorted(reviewed_ids),
            "explicit_clinical_acceptance": False,
            "findings": findings,
            "unavailable_measurements": "No unsupported severity or calibrated confidence is generated.",
        },
        "ipr": {
            "state": "UNAVAILABLE",
            "recorded_measurements": [
                {
                    "finding_id": item["finding_id"],
                    "kind": item["kind"],
                    "stage_id": item["stage_id"],
                    "measurement_mm": item["measurement_mm"],
                    "doctor_review_status": item["doctor_review_status"],
                }
                for item in findings
                if item["kind"] in {"contact", "proximity"}
            ],
            "approved_amounts": [],
            "clinical_calculation_or_approval": "UNAVAILABLE",
            "reason": "The Screen 3 session provides automated contact/proximity evidence only; it has no approved IPR amount.",
        },
        "attachments": {
            "state": "UNAVAILABLE",
            "records": [],
            "reason": "No persisted Screen 3 attachment-placement record is available for this revision.",
            "clinical_placement_validation": False,
        },
        "missing_and_extractions": {
            "context": dict(extraction_context),
            "reliable_space_measurement": False,
            "measurement_state": "UNAVAILABLE",
        },
        "export": {
            "state": "AVAILABLE" if (export_decision or {}).get("allowed") is True else "BLOCKED",
            "reason": (export_decision or {}).get("reason"),
            "message": (export_decision or {}).get("message"),
            "session_id": session_id,
            "revision_id": expected_version_id,
            "staging_id": staging.get("staging_id"),
            "stage_indexes": list(range(int(staging.get("stage_count") or 0))),
            "artifacts": [],
            "requested_stages": [],
            "partial_or_blocked_status": (
                "No package has been generated or downloaded; export remains availability-only."
                if (export_decision or {}).get("allowed") is True
                else "No H1 export manifest or downloadable artifact is available."
            ),
            "package_generated": False,
            "clinical_acceptance": False,
        },
    }
    report["report_sha256"] = _sha256(report)
    return report


def render_clinical_report_html(report: Mapping[str, Any]) -> str:
    def esc(value: Any) -> str:
        return html.escape("" if value is None else str(value))

    findings = report.get("clinical_findings", {}).get("findings", [])
    finding_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            esc(item.get("finding_id")), esc(item.get("kind")), esc(item.get("stage_id")),
            esc(item.get("tooth_a")), esc(item.get("tooth_b")),
            esc(item.get("measurement_mm") if item.get("measurement_mm") is not None else "UNAVAILABLE"),
        )
        for item in findings
    ) or '<tr><td colspan="6">No automated findings available for this revision.</td></tr>'

    tooth_rows = "".join(
        "<tr><td>FDI {}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            esc(item.get("fdi_number")), esc(item.get("status")), esc(item.get("provenance")),
            esc(item.get("identity_source")),
        )
        for item in report.get("tooth_status", [])
    )

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Aligner Studio Clinical Report</title>
<style>@page {{ margin: 18mm }} body {{ font-family: Arial, sans-serif; color:#1f2933; margin:0; }}
main {{ max-width: 210mm; margin:auto; padding:20mm 12mm }} h1 {{ border-bottom:2px solid #263238; padding-bottom:8px }}
h2 {{ margin-top:28px; border-bottom:1px solid #b0bec5; padding-bottom:5px }} table {{ width:100%; border-collapse:collapse; margin-top:10px }}
th,td {{ border:1px solid #cfd8dc; padding:7px; text-align:left; font-size:11px }} th {{ background:#eceff1 }}
.notice {{ background:#fff8e1; border-left:4px solid #f9a825; padding:10px }} .muted {{ color:#546e7a }}</style></head>
<body><main>
<h1>Aligner Studio Clinical Report</h1>
<p class="notice"><strong>Generated report — not clinically approved.</strong> This document contains engineering and doctor-review evidence only.</p>
<h2>A. Case Information</h2><table>
<tr><th>Case identifier</th><td>{esc(report.get('case_id'))}</td></tr>
<tr><th>TreatmentSession identifier</th><td>{esc(report.get('session_id'))}</td></tr>
<tr><th>Source revision</th><td>{esc(report.get('source_revision_id'))}</td></tr>
<tr><th>Generated at</th><td>{esc(report.get('generated_at'))}</td></tr>
<tr><th>Report version</th><td>{esc(report.get('report_version'))}</td></tr>
<tr><th>Report SHA-256</th><td>{esc(report.get('report_sha256'))}</td></tr>
</table>
<h2>B. Tooth Status</h2><table><thead><tr><th>FDI</th><th>Status</th><th>Provenance</th><th>Identity source</th></tr></thead><tbody>{tooth_rows}</tbody></table>
<h2>C. Treatment Stages</h2><pre>{esc(json.dumps(report.get('treatment_stages'), sort_keys=True, indent=2))}</pre>
<h2>D. Clinical Findings</h2><table><thead><tr><th>Finding</th><th>Kind</th><th>Stage</th><th>Tooth A</th><th>Tooth B</th><th>Measurement mm</th></tr></thead><tbody>{finding_rows}</tbody></table>
<h2>E. IPR</h2><pre>{esc(json.dumps(report.get('ipr'), sort_keys=True, indent=2))}</pre>
<h2>F. Attachments</h2><pre>{esc(json.dumps(report.get('attachments'), sort_keys=True, indent=2))}</pre>
<h2>G. Missing Teeth and Planned Extractions</h2><pre>{esc(json.dumps(report.get('missing_and_extractions'), sort_keys=True, indent=2))}</pre>
<h2>H. Export Information</h2><pre>{esc(json.dumps(report.get('export'), sort_keys=True, indent=2))}</pre>
<p class="muted">Page footer: Aligner Studio report {esc(report.get('report_version'))} — source revision {esc(report.get('source_revision_id'))}</p>
</main></body></html>"""
