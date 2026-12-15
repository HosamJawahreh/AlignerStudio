from __future__ import annotations

import pytest

from app.verify_review import ReviewError, _load, set_absent_fdi


def _contexts() -> dict:
    def tooth(instance: int, sequence: int, fdi: int, identity_state: str) -> dict:
        return {
            "tooth_instance_id": f"lower:instance:{instance}",
            "arch": "lower",
            "sequence_index": sequence,
            "model_proposed": {
                "fdi_candidate": fdi,
                "identity_state": identity_state,
                "reasons": [],
            },
        }

    return {
        "lower": {
            "problems": [],
            "binding": {
                "source_scan_sha256": "source",
                "segmentation_artifact_sha256": "segmentation",
                "identity_artifact_sha256": "identity",
                "rebuilt_mesh_sha256": "rebuild",
            },
            "teeth": [
                tooth(10, 0, 48, "requires_review"),
                tooth(15, 1, 47, "requires_review"),
                tooth(8, 2, 46, "requires_review"),
                tooth(3, 3, 34, "verified"),
                tooth(6, 4, 36, "verified"),
            ],
        }
    }


def _store_in(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr("app.verify_review.store_dir", lambda case_id: tmp_path / case_id)


def test_confirming_lower_35_atomically_confirms_the_46_48_proposals(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _store_in(monkeypatch, tmp_path)

    result = set_absent_fdi(
        "case",
        _contexts(),
        "lower",
        35,
        "set",
        ["lower:instance:8", "lower:instance:15", "lower:instance:10"],
    )

    assert result["absent_fdi"] == {"lower": [35]}
    confirmed = {
        tooth["fdi"]: tooth["status"]
        for tooth in result["teeth"]
        if tooth["fdi"] in (46, 47, 48)
    }
    assert confirmed == {46: "doctor_confirmed", 47: "doctor_confirmed", 48: "doctor_confirmed"}
    saved = _load("case")
    assert saved is not None
    assert sum(event.get("action") == "set" for event in saved["events"]) == 3
    assert all(
        event.get("confirmation_context") == {"arch": "lower", "absent_fdi": 35}
        for event in saved["events"]
        if event.get("action") == "set"
    )


def test_invalid_batch_leaves_the_review_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _store_in(monkeypatch, tmp_path)

    with pytest.raises(ReviewError, match="current 46–48 proposals changed"):
        set_absent_fdi(
            "case",
            _contexts(),
            "lower",
            35,
            "set",
            ["lower:instance:8"],
        )

    assert not (tmp_path / "case" / "review.json").exists()


def test_manual_missing_fdi_does_not_confirm_neighboring_proposals(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _store_in(monkeypatch, tmp_path)

    result = set_absent_fdi("case", _contexts(), "lower", 35, "set")

    statuses = {
        tooth["tooth_instance_id"]: tooth["status"]
        for tooth in result["teeth"]
        if tooth["tooth_instance_id"] in {
            "lower:instance:8",
            "lower:instance:15",
            "lower:instance:10",
        }
    }
    assert set(statuses.values()) == {"requires_review"}
