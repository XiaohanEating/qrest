from run_rq2_rq6_supplement import (
    configuration_for,
    direct_probes,
    dynamic_recovery,
    execution_graph,
    finite_recovery,
    incomplete_graph,
)
from tcad_incremental.recovery import audit_graph


def test_ast_recovers_quits_noise_from_incomplete_declaration():
    audit = audit_graph(incomplete_graph("Quits"))
    assert "noise" in audit.predicted_reads["circuit"]
    assert not audit.unresolved["circuit"]


def test_dynamic_subscript_remains_unresolved_instead_of_using_complete_graph():
    audit = audit_graph(incomplete_graph("Stim", "dynamic"))
    assert "noise_key" in audit.predicted_reads["circuit"]
    assert "physical_error_rate" not in audit.predicted_reads["circuit"]
    assert audit.unresolved["circuit"]


def quits_dem_case():
    case = {"project": "Quits", "organization": "explicit", "code": "HGP", "change": "dem"}
    case["base"], case["changed"] = configuration_for(case)
    return case


def test_dem_probe_changes_export_and_content():
    case = quits_dem_case()
    probes = direct_probes(case)
    dem = next(row for row in probes if row["producer"] == "dem" and row["coordinate"] == "decompose_errors")
    assert dem["status"] == "executed" and dem["changed"] is True
    assert dem["base_digest"] != dem["variant_digest"]


def test_finite_recovery_excludes_reserved_alternate_coordinate():
    case = {"project": "Stim", "organization": "dynamic", "change": "dynamic_alternate"}
    case["base"], case["changed"] = configuration_for(case)
    probes = direct_probes(case, development=True)
    _, predicted, unprobed = finite_recovery(case, probes)
    assert "alternate_error_rate" not in predicted["circuit"]
    assert "alternate_error_rate" in unprobed["circuit"]


def test_nonconservative_graph_does_not_implicitly_force_unresolved_closure():
    case = quits_dem_case()
    probes = direct_probes(case)
    finite_graph, _, unprobed = finite_recovery(case, probes)
    audit = audit_graph(incomplete_graph(case["project"]))
    plain = execution_graph(case, True, False, False, audit, finite_graph, unprobed)
    conservative = execution_graph(case, False, False, True, audit, finite_graph, unprobed)
    assert all(not producer.unresolved_accesses for producer in plain.producers.values())
    assert conservative.conservative_closure
