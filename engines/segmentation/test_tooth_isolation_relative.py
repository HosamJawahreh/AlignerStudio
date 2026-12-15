from engines.segmentation.tooth_isolation import flag_relative_small_instances


def test_severe_relative_fragment_is_reviewed_without_removing_it():
    teeth = [
        {"tooth_ref": f"t{i}", "face_count": 8000, "bbox_extents_mm": [8, 9, 10],
         "review_findings": [], "status": "valid"}
        for i in range(5)
    ]
    teeth.append({"tooth_ref": "fragment", "face_count": 800,
                  "bbox_extents_mm": [2, 3, 4], "review_findings": [], "status": "valid"})
    flag_relative_small_instances(teeth)
    assert len(teeth) == 6
    assert all(tooth["status"] == "valid" for tooth in teeth[:5])
    assert teeth[-1]["status"] == "requires_review"
    assert teeth[-1]["review_findings"][0]["code"] == "relative_small_instance"
