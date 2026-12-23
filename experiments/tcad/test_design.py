from tcad_incremental.design import build_design


def test_design_counts_unique_ids_and_physical_split():
    design = build_design()
    assert design["counts"] == {
        "designs": 142, "development": 79, "holdout": 63,
        "stim": 62, "quits": 80, "faults": 34,
    }
    ids = [row["id"] for row in design["designs"]]
    assert len(ids) == len(set(ids))
    for row in design["designs"]:
        if row["project"] == "Stim":
            assert row["split"] == ("holdout" if row["configuration"]["distance"] == 5 else "development")
        else:
            assert row["split"] == ("holdout" if row["configuration"]["code"] == "QLP" else "development")


def test_execution_orders_and_fault_enumeration():
    design = build_design()
    original = design["orders"]["original"]
    assert len(original) == 142
    for name, order in design["orders"].items():
        if name == "revisit":
            assert len(order) == 178
        else:
            assert len(order) == 142
        assert set(order) == set(original)
    assert len(design["faults"]) == 34
    assert any(row["fault_type"] == "multiple_omissions" for row in design["faults"])
    assert any(row["split"] == "holdout" for row in design["faults"])


def test_quits_legal_domains_include_bb_custom_and_decoder_compatibility():
    design = build_design()
    quits = [row for row in design["designs"] if row["project"] == "Quits"]
    assert any(row["configuration"]["code"] == "BB" and row["configuration"]["extractor"] == "custom"
               for row in quits)
    for row in quits:
        assert row["configuration"]["decompose_errors"] == (row["configuration"]["decoder"] == "PyMatching")
        if row["configuration"]["code"] == "BB":
            assert row["configuration"]["decoder"] == "BP-OSD"
