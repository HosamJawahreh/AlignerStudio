from app import confirmed_absence, confirmed_dentition
from app.verify_review import _absence_consistency_findings, _with_confirmed_empty_positions


def _contexts(source="scan-a", labels="labels-a"):
    return {
        "lower": {
            "problems": [],
            "binding": {
                "source_scan_sha256": source,
                "segmentation_artifact_sha256": labels,
                "identity_artifact_sha256": "identity-a",
                "rebuilt_mesh_sha256": None,
            },
            "teeth": [],
        }
    }


def test_confirmed_absence_survives_rebuild_but_not_new_scan_or_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(confirmed_absence, "_path", lambda _case_id: tmp_path / "record.json")
    contexts = _contexts()
    confirmed_absence.set_position("case-a", contexts, "lower", 35, "set")
    confirmed_absence.set_position("case-a", contexts, "lower", 45, "set")
    assert confirmed_absence.current("case-a", contexts) == {"lower": [35, 45]}
    rebuilt = _contexts()
    rebuilt["lower"]["binding"]["rebuilt_mesh_sha256"] = "new-rebuild"
    assert confirmed_absence.current("case-a", rebuilt) == {"lower": [35, 45]}
    assert confirmed_absence.current("case-a", _contexts(source="scan-b")) == {}
    assert confirmed_absence.current("case-a", _contexts(labels="labels-b")) == {}
    assert confirmed_absence.current("case-b", contexts) == {}


def test_empty_position_hides_uncertain_proposal_but_keeps_model_evidence():
    tooth = {
        "arch": "lower",
        "status": "requires_review",
        "proposed_fdi": 45,
        "model_proposed": {"fdi_candidate": 45, "identity_state": "requires_review"},
    }
    visible = _with_confirmed_empty_positions([tooth], {"lower": [45]})[0]
    assert visible["proposed_fdi"] is None
    assert visible["model_proposed"]["fdi_candidate"] == 45
    assert tooth["proposed_fdi"] == 45


def test_confirmed_absences_block_overfull_arch_without_guessing_extra_instance():
    teeth = [
        {"arch": "lower", "status": "verified", "fdi": None, "tooth_instance_id": f"i-{index}"}
        for index in range(15)
    ]
    assert _absence_consistency_findings(teeth, {"lower": [35, 45]}) == [{
        "code": "tooth_count_exceeds_available_fdi_positions",
        "arch": "lower",
        "segmented_instances": 15,
        "confirmed_absent_positions": 2,
        "available_positions": 14,
    }]


def test_complete_arch_correction_is_bound_and_excludes_only_reviewed_outlier(tmp_path, monkeypatch):
    monkeypatch.setattr(confirmed_absence, "_path", lambda _case_id: tmp_path / "absent.json")
    monkeypatch.setattr(confirmed_dentition, "_path", lambda _case_id: tmp_path / "dentition.json")
    contexts = _contexts()
    contexts["lower"]["teeth"] = [
        {"tooth_instance_id": f"lower:instance:{index}", "arch": "lower",
         "sequence_index": index, "model_proposed": {
             "fdi_candidate": None, "identity_state": "requires_review", "reasons": []}}
        for index in range(15)
    ]
    contexts["lower"]["segmentation_size_findings"] = [
        {"code": "relative_small_instance", "tooth_ref": "lower:instance:0", "arch": "lower"}
    ]
    confirmed_absence.set_position("case-a", contexts, "lower", 35, "set")
    confirmed_absence.set_position("case-a", contexts, "lower", 45, "set")
    present = [48, 47, 46, 44, 43, 42, 41, 31, 32, 33, 34, 36, 37, 38]
    saved = confirmed_dentition.set_arch(
        "case-a", contexts, "lower", present, "lower:instance:0"
    )
    assert saved["fdi_by_tooth_ref"]["lower:instance:1"] == 48
    assert len(saved["fdi_by_tooth_ref"]) == 14
    assert confirmed_dentition.current("case-a", contexts)["lower"] == saved
    assert confirmed_dentition.current("case-a", _contexts(source="scan-b")) == {}
