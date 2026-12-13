"""Bridge a TreatmentSession into the V1 manufacturing-preparation context.

The BUILDING_PLAN path stores real staging geometry on a treatment session, not on
arch `treatment_setups` / `staging_documents`. Manufacturing prep and export bind to
session plan/staging/validation hashes and may resolve clinical stage meshes for an
arch. Shells remain DERIVED_GEOMETRY or NOT_AVAILABLE/FAILED — clinical crowns are
never renamed into manufacturing shells.
"""

from __future__ import annotations

from typing import Any


def _artifact_arch_name(item: dict[str, Any]) -> str | None:
    recorded = item.get("arch")
    if isinstance(recorded, dict):
        name = recorded.get("arch")
        return str(name) if name else None
    if recorded is None:
        return None
    return str(recorded)


def _source_hashes(artifacts: list[dict[str, Any]], arch: str) -> dict[str, str | None]:
    source_sha256 = None
    prepared_sha256 = None
    for item in artifacts:
        if not isinstance(item, dict) or item.get("role") == "BITE_REGISTRATION":
            continue
        if _artifact_arch_name(item) != arch:
            continue
        source_sha256 = item.get("sha256")
        prepared_sha256 = item.get("prepared_sha256")
    return {"source_sha256": source_sha256, "prepared_sha256": prepared_sha256}


def _attachment_records(session: Any) -> list[dict[str, Any]]:
    adjuncts = getattr(session, "adjuncts", None)
    attachments = getattr(adjuncts, "attachments", None) if adjuncts is not None else None
    sites = getattr(attachments, "sites", None) if attachments is not None else None
    rows: list[dict[str, Any]] = []
    for site in sites or ():
        mesh_hash = getattr(site, "mesh_hash", None) or getattr(site, "geometry_hash", None)
        rows.append(
            {
                "record_id": getattr(site, "site_id", None) or getattr(site, "id", None),
                "instance_id": getattr(site, "tooth_ref", None)
                or getattr(site, "instance_id", None),
                "stale": bool(getattr(site, "stale", False)),
                "derived_geometry": {
                    "mesh_hash": mesh_hash,
                    "truth_state": "DERIVED_GEOMETRY" if mesh_hash else "NOT_AVAILABLE",
                    "baked_into_anatomy": False,
                },
            }
        )
    return rows


def session_binding(session: Any) -> dict[str, Any]:
    proposal = getattr(session, "proposal", None)
    staging = getattr(session, "staging", None)
    validation = getattr(session, "validation", None)
    return {
        "plan_id": getattr(proposal, "plan_id", None),
        "plan_version_id": getattr(proposal, "version_id", None),
        "staging_id": getattr(staging, "staging_id", None),
        "validation_report_id": getattr(validation, "report_id", None),
        "source_kind": getattr(session, "source_kind", None),
        "planning_mode": getattr(session, "planning_mode", None),
        "experimental": bool(getattr(session, "experimental", False)),
        "fixture": bool(getattr(proposal, "fixture", False)),
    }


def resolve_stage_arch_mesh(
    session: Any,
    *,
    arch: str,
    stage_index: int | None,
) -> dict[str, Any] | None:
    """Concatenate real clinical stage meshes for one arch.

    Returns planning/clinical geometry only (`geometry_kind=clinical_stage_mesh`).
    Does not fabricate gingiva, roots, shells, or FDI.
    """
    staging = getattr(session, "staging", None)
    stages = list(getattr(staging, "stages", ()) or ())
    if not stages:
        return None
    if stage_index is None:
        stage_index = 0
    if not 0 <= int(stage_index) < len(stages):
        return None
    stage = stages[int(stage_index)]
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    tooth_refs: list[str] = []
    null_fdi = 0
    for state in getattr(stage, "tooth_states", ()) or ():
        if str(getattr(state, "arch", "") or "") != arch:
            continue
        verts = getattr(state, "vertices", None) or ()
        mesh_faces = getattr(state, "final_target_faces", None) or getattr(
            state, "source_faces", None
        ) or ()
        if not verts or not mesh_faces:
            continue
        offset = len(vertices)
        for point in verts:
            vertices.append([float(point[0]), float(point[1]), float(point[2])])
        for face in mesh_faces:
            faces.append([int(face[0]) + offset, int(face[1]) + offset, int(face[2]) + offset])
        ref = getattr(state, "tooth_ref", None) or str(getattr(state, "source_instance_id", ""))
        tooth_refs.append(str(ref))
        if getattr(state, "tooth_number", None) is None:
            null_fdi += 1
    if not vertices or not faces:
        return None
    return {
        "vertices": vertices,
        "faces": faces,
        "arch": arch,
        "stage_index": int(stage_index),
        "stage_id": getattr(stage, "stage_id", None),
        "tooth_count": len(tooth_refs),
        "tooth_refs": tooth_refs,
        "null_fdi_count": null_fdi,
        "geometry_kind": "clinical_stage_mesh",
        "geometry_role": "PLANNED_MESH",
        "anatomy": False,
        "manufacturing_shell": False,
        "presentation": False,
    }


def build_manufacturing_context(
    *,
    case_id: str,
    artifacts: list[dict[str, Any]] | None,
    setups: dict[str, Any] | None,
    stagings: dict[str, Any] | None,
    validation: dict[str, Any] | None,
    session: Any | None = None,
) -> dict[str, Any]:
    """Case manufacturing context, preferring treatment-session bindings when present."""
    artifact_rows = [item for item in (artifacts or []) if isinstance(item, dict)]
    context: dict[str, Any] = {
        "case_id": case_id,
        "artifacts": artifact_rows,
        "setups": setups or {},
        "stagings": stagings or {},
        "validation": validation,
    }
    if session is None:
        return context

    binding = session_binding(session)
    stages = list(getattr(getattr(session, "staging", None), "stages", ()) or ())
    stage_rows = [{"stage_index": getattr(stage, "stage_index", index)} for index, stage in enumerate(stages)]
    attachments = _attachment_records(session)
    session_setups: dict[str, Any] = {}
    session_stagings: dict[str, Any] = {}
    for arch in ("upper", "lower"):
        hashes = _source_hashes(artifact_rows, arch)
        mesh = resolve_stage_arch_mesh(session, arch=arch, stage_index=0)
        if mesh is None and not hashes["source_sha256"]:
            continue
        setup_id = binding["plan_version_id"] or binding["plan_id"] or f"session-setup-{arch}"
        staging_id = binding["staging_id"] or f"session-staging-{arch}"
        session_setups[arch] = {
            "active_setup_id": setup_id,
            "setups": [
                {
                    "setup_id": setup_id,
                    "version": 1,
                    "plan_id": binding["plan_id"],
                    "plan_version_id": binding["plan_version_id"],
                }
            ],
        }
        session_stagings[arch] = {
            "active_staging_id": staging_id,
            "stagings": [
                {
                    "staging_id": staging_id,
                    "version": 1,
                    "stages": stage_rows,
                    "attachment_records": attachments,
                }
            ],
        }

    # Prefer explicit arch documents when present; otherwise expose session projections.
    if not context["setups"]:
        context["setups"] = session_setups
    if not context["stagings"]:
        context["stagings"] = session_stagings
    if not isinstance(context.get("validation"), dict) or not context["validation"]:
        report_id = binding["validation_report_id"]
        if report_id:
            context["validation"] = {
                "active_report_id": report_id,
                "reports": [
                    {
                        "validation_id": report_id,
                        "version": 1,
                        "content_hash": report_id,
                    }
                ],
            }
    context["treatment_session"] = session
    context["session_binding"] = binding
    return context


def enrich_payload_from_session(payload: dict[str, Any], session: Any | None) -> dict[str, Any]:
    """Fill stage/arch clinical mesh from the treatment session when the client omitted it."""
    if session is None:
        return payload
    enriched = dict(payload)
    if enriched.get("vertices") is not None or enriched.get("faces") is not None:
        return enriched
    if str(enriched.get("geometry_role") or "") == "PRESENTATION_ONLY":
        return enriched
    arch = str(enriched.get("arch") or "upper")
    stage_index = enriched.get("stage_index")
    mesh = resolve_stage_arch_mesh(session, arch=arch, stage_index=stage_index)
    if mesh is None:
        return enriched
    enriched["vertices"] = mesh["vertices"]
    enriched["faces"] = mesh["faces"]
    enriched["geometry_role"] = mesh["geometry_role"]
    enriched["session_geometry"] = {
        "geometry_kind": mesh["geometry_kind"],
        "tooth_count": mesh["tooth_count"],
        "tooth_refs": mesh["tooth_refs"],
        "null_fdi_count": mesh["null_fdi_count"],
        "stage_id": mesh["stage_id"],
        "manufacturing_shell": False,
    }
    return enriched
