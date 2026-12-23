from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tcad_incremental import (
    ArtifactStore,
    DependencyGraph,
    IncrementalEngine,
    UnresolvedAccess,
    audit_provenance,
    compare_runs,
    full_rerun,
)
from tcad_incremental.workflows.stim_memory import (
    DEFAULT_CONFIGURATION,
    make_stim_memory_graph,
    required_configuration_reads,
)


def configuration(**changes):
    result = dict(DEFAULT_CONFIGURATION)
    result.update(changes)
    return result


def test_real_incremental_noise_change_matches_independent_full_rerun(tmp_path):
    graph = make_stim_memory_graph()
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "stim-test-env")
    old = configuration(shots=128)
    new = configuration(shots=128, physical_error_rate=0.05)
    engine.execute(old)
    candidate = engine.execute(new)
    reference = full_rerun(graph, new, tmp_path / "reference", "stim-test-env")
    comparison = compare_runs(reference, candidate)
    assert not comparison["inconsistent_run"]
    assert comparison["compared_nodes"] == 5
    assert all(node["status"] == "built" for node in candidate.nodes.values())
    assert audit_provenance(candidate, required_configuration_reads())["mismatch_count"] == 0


def test_real_sampling_and_seed_changes_reuse_circuit_and_dem(tmp_path):
    graph = make_stim_memory_graph()
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "stim-test-env")
    engine.execute(configuration(shots=64))
    more = engine.execute(configuration(shots=128))
    assert more.nodes["circuit"]["status"] == "reused"
    assert more.nodes["dem"]["status"] == "reused"
    assert more.nodes["samples"]["status"] == "built"
    assert more.artifacts["samples"]["detectors"].shape[0] == 128
    assert more.artifacts["samples"]["observables"].shape[0] == 128
    reference = full_rerun(graph, configuration(shots=128), tmp_path / "reference-more", "stim-test-env")
    assert not compare_runs(reference, more)["inconsistent_run"]
    reseeded = engine.execute(configuration(shots=128, sampler_seed=11))
    assert reseeded.nodes["circuit"]["status"] == "reused"
    assert reseeded.nodes["dem"]["status"] == "reused"
    assert reseeded.nodes["samples"]["status"] == "built"
    assert not np.array_equal(
        reseeded.artifacts["samples"]["detectors"], more.artifacts["samples"]["detectors"])


def test_missing_real_noise_dependency_reuses_stale_scientific_output(tmp_path):
    incomplete = make_stim_memory_graph("missing_noise")
    complete = make_stim_memory_graph("complete")
    engine = IncrementalEngine(incomplete, ArtifactStore(tmp_path / "incremental"), "stim-test-env")
    old = configuration(shots=256)
    new = configuration(shots=256, physical_error_rate=0.05)
    initial = engine.execute(old)
    stale = engine.execute(new)
    reference = full_rerun(complete, new, tmp_path / "reference", "stim-test-env")
    assert stale.nodes["circuit"]["status"] == "reused"
    assert stale.artifacts["circuit"] == initial.artifacts["circuit"]
    assert str(stale.artifacts["circuit"]) != str(reference.artifacts["circuit"])
    assert np.array_equal(
        stale.artifacts["logical_failure"]["failures"],
        initial.artifacts["logical_failure"]["failures"])
    assert not np.array_equal(
        stale.artifacts["logical_failure"]["failures"],
        reference.artifacts["logical_failure"]["failures"])
    assert compare_runs(reference, stale)["inconsistent_run"]
    audit = audit_provenance(stale, required_configuration_reads())
    assert audit["mismatch_count"] > 0
    assert any(row["coordinate"] == "physical_error_rate" for row in audit["mismatches"])


def test_real_unresolved_access_forces_downstream_and_persistent_stim_roundtrip(tmp_path):
    unresolved = make_stim_memory_graph("unresolved")
    store = ArtifactStore(tmp_path / "unresolved-store")
    engine = IncrementalEngine(unresolved, store, "stim-test-env")
    engine.execute(configuration(shots=32))
    forced = engine.execute(configuration(shots=32))
    assert all(node["status"] == "forced-rebuild" for node in forced.nodes.values())

    complete = make_stim_memory_graph("complete")
    complete_store = ArtifactStore(tmp_path / "complete-store")
    first = IncrementalEngine(complete, complete_store, "stim-test-env").execute(configuration(shots=32))
    second = IncrementalEngine(complete, complete_store, "stim-test-env").execute(configuration(shots=32))
    assert all(node["status"] == "reused" for node in second.nodes.values())
    assert not compare_runs(first, second)["inconsistent_run"]


def circuit_noise_probability(circuit) -> float:
    return next(
        instruction.gate_args_copy()[0]
        for instruction in circuit.flattened()
        if instruction.name == "DEPOLARIZE2")


@pytest.mark.parametrize("probability", [
    0.0123456789,
    0.1 + 2.0 ** -40,
    0.000000000123456789,
])
def test_persistent_circuit_preserves_exact_probability_and_scientific_output(tmp_path, probability):
    graph = make_stim_memory_graph()
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "stim-precision-env")
    initial = configuration(shots=256, physical_error_rate=probability)
    increased = configuration(shots=512, physical_error_rate=probability)
    engine.execute(initial)
    candidate = engine.execute(increased)
    reference = full_rerun(graph, increased, tmp_path / "reference", "stim-precision-env")
    assert candidate.nodes["circuit"]["status"] == "reused"
    assert candidate.nodes["dem"]["status"] == "reused"
    assert candidate.artifacts["circuit"] == reference.artifacts["circuit"]
    assert circuit_noise_probability(candidate.artifacts["circuit"]).hex() == probability.hex()
    assert not compare_runs(reference, candidate)["inconsistent_run"]
    assert np.array_equal(
        candidate.artifacts["logical_failure"]["failures"],
        reference.artifacts["logical_failure"]["failures"])


def test_display_equal_probabilities_have_distinct_cache_entries_and_exact_revisit(tmp_path):
    first_probability = 0.01234567891
    second_probability = 0.01234567892
    graph = make_stim_memory_graph()
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "stim-precision-env")
    first = engine.execute(configuration(shots=64, physical_error_rate=first_probability))
    second = engine.execute(configuration(shots=64, physical_error_rate=second_probability))
    assert second.nodes["circuit"]["status"] == "built"
    assert str(first.artifacts["circuit"]) == str(second.artifacts["circuit"])
    assert first.artifacts["circuit"] != second.artifacts["circuit"]
    revisited = engine.execute(configuration(shots=64, physical_error_rate=first_probability))
    assert all(node["status"] == "reused" for node in revisited.nodes.values())
    assert revisited.artifacts["circuit"] == first.artifacts["circuit"]
    reference = full_rerun(
        graph, configuration(shots=64, physical_error_rate=first_probability),
        tmp_path / "reference", "stim-precision-env")
    assert not compare_runs(reference, revisited)["inconsistent_run"]


def test_unresolved_missing_noise_completes_for_change_repeat_and_revisit(tmp_path):
    incomplete = make_stim_memory_graph("missing_noise")
    circuit = replace(
        incomplete.producers["circuit"],
        unresolved_accesses=(UnresolvedAccess("build_circuit", "unknown noise read"),))
    candidate_graph = DependencyGraph([
        circuit if producer.name == "circuit" else producer
        for producer in incomplete.producers.values()])
    reference_graph = make_stim_memory_graph("complete")
    engine = IncrementalEngine(
        candidate_graph, ArtifactStore(tmp_path / "incremental"), "stim-unresolved-env")
    configurations = [
        configuration(shots=128),
        configuration(shots=128, physical_error_rate=0.05),
        configuration(shots=128, physical_error_rate=0.05),
        configuration(shots=128),
    ]
    run_ids = set()
    for index, config in enumerate(configurations):
        candidate = engine.execute(config)
        reference = full_rerun(
            reference_graph, config, tmp_path / f"reference-{index}", "stim-unresolved-env")
        assert not compare_runs(reference, candidate)["inconsistent_run"]
        assert candidate.metrics["forced_rebuild_nodes"] == 5
        assert candidate.metrics["run_isolated_nodes"] == 5
        assert all(node["storage_scope"] == "run_isolated" for node in candidate.nodes.values())
        assert circuit_noise_probability(candidate.artifacts["circuit"]) == config["physical_error_rate"]
        assert audit_provenance(candidate, required_configuration_reads())["mismatch_count"] == 0
        run_ids.add(candidate.metrics["run_id"])
    assert len(run_ids) == len(configurations)
    assert not list((tmp_path / "incremental" / "entries").glob("*.cache"))
