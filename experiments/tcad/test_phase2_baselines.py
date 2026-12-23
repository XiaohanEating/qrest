from __future__ import annotations

import numpy as np
import pytest

from tcad_incremental import ArtifactStore, DependencyGraph, Producer, compare_runs, full_rerun
from tcad_incremental.baselines import (
    DirectNativeExecutor,
    DynamicDependencyTraceExecutor,
    JoblibMemoryExecutor,
    WholeConfigurationCacheExecutor,
)
from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION, make_stim_memory_graph


def config(**changes):
    result = dict(DEFAULT_CONFIGURATION)
    result.update(changes)
    return result


def test_direct_native_matches_full_rerun_without_artifact_store(tmp_path, monkeypatch):
    graph = make_stim_memory_graph()
    direct = DirectNativeExecutor(graph, "phase2-test")
    configuration = config(shots=64)
    reference = full_rerun(graph, configuration, tmp_path / "reference", "phase2-test")

    def forbidden_store(*args, **kwargs):
        raise AssertionError("Direct Native invoked ArtifactStore")

    monkeypatch.setattr(ArtifactStore, "__init__", forbidden_store)
    candidate = direct.execute(configuration)
    assert not compare_runs(reference, candidate)["inconsistent_run"]
    assert candidate.metrics["store"]["footprint_bytes"] == 0
    assert candidate.metrics["stages"]["storage"]["wall_s"] == 0
    assert candidate.metrics["stages"]["lookup"]["wall_s"] == 0


def test_whole_configuration_cache_rebuilds_all_on_change_and_reuses_exact_revisit(tmp_path):
    graph = make_stim_memory_graph()
    executor = WholeConfigurationCacheExecutor(
        graph, ArtifactStore(tmp_path / "whole"), "phase2-test")
    base = config(shots=64)
    more = config(shots=128)
    first = executor.execute(base)
    changed = executor.execute(more)
    assert all(node["status"] == "built" for node in first.nodes.values())
    assert all(node["status"] == "built" for node in changed.nodes.values())
    reference = full_rerun(graph, more, tmp_path / "reference-more", "phase2-test")
    assert not compare_runs(reference, changed)["inconsistent_run"]
    repeated = executor.execute(more)
    assert all(node["status"] == "reused" for node in repeated.nodes.values())
    revisited = executor.execute(base)
    base_reference = full_rerun(graph, base, tmp_path / "reference-base", "phase2-test")
    assert all(node["status"] == "reused" for node in revisited.nodes.values())
    assert not compare_runs(base_reference, revisited)["inconsistent_run"]


def test_joblib_native_cache_executes_and_reuses_real_functions(tmp_path):
    graph = make_stim_memory_graph()
    executor = JoblibMemoryExecutor(graph, tmp_path / "joblib", "phase2-test")
    initial = executor.execute(config(shots=64))
    assert all(node["status"] == "built" for node in initial.nodes.values())
    repeated = executor.execute(config(shots=64))
    assert all(node["status"] == "reused" for node in repeated.nodes.values())
    direct = DirectNativeExecutor(graph, "phase2-test").execute(config(shots=64))
    comparison = compare_runs(direct, repeated)
    assert comparison["inconsistent_nodes"] == ["dem"]
    assert comparison["artifact_equality"]["predictions"] is True
    assert comparison["artifact_equality"]["logical_failure"] is True
    more = executor.execute(config(shots=128))
    assert more.nodes["circuit"]["status"] == "reused"
    assert more.nodes["dem"]["status"] == "reused"
    assert more.nodes["samples"]["status"] == "built"
    assert more.artifacts["samples"]["detectors"].shape[0] == 128
    more_direct = DirectNativeExecutor(graph, "phase2-test").execute(config(shots=128))
    more_comparison = compare_runs(more_direct, more)
    assert more_comparison["inconsistent_nodes"] == ["dem"]
    assert more_comparison["artifact_equality"]["logical_failure"] is True


def test_dynamic_trace_recovers_dictionary_dependencies_and_reuses_valid_nodes(tmp_path):
    graph = make_stim_memory_graph()
    executor = DynamicDependencyTraceExecutor(
        graph, ArtifactStore(tmp_path / "dynamic"), "phase2-test")
    initial = executor.execute(config(shots=64))
    assert set(initial.metrics["dependency_trace"]["circuit"]["configuration_reads"]) == {
        "distance", "rounds", "physical_error_rate"}
    repeated = executor.execute(config(shots=64))
    assert all(node["status"] == "reused" for node in repeated.nodes.values())
    direct = DirectNativeExecutor(graph, "phase2-test").execute(config(shots=64))
    assert not compare_runs(direct, repeated)["inconsistent_run"]
    more = executor.execute(config(shots=128))
    assert more.nodes["circuit"]["status"] == "reused"
    assert more.nodes["dem"]["status"] == "reused"
    assert more.nodes["samples"]["status"] == "built"
    assert more.metrics["trace_wall_s"] > 0
    more_direct = DirectNativeExecutor(graph, "phase2-test").execute(config(shots=128))
    assert not compare_runs(more_direct, more)["inconsistent_run"]


GLOBAL_TEST_SCALE = 2


def global_producer(configuration, inputs):
    return configuration["value"] * GLOBAL_TEST_SCALE


def test_dynamic_trace_snapshots_scalar_global_state(tmp_path):
    global GLOBAL_TEST_SCALE
    original = GLOBAL_TEST_SCALE
    try:
        graph = DependencyGraph([
            Producer("global", global_producer, reads=("value",), implementation="global-test-v1")])
        executor = DynamicDependencyTraceExecutor(
            graph, ArtifactStore(tmp_path / "dynamic-global"), "phase2-test")
        first = executor.execute({"value": 3})
        assert first.artifacts["global"] == 6
        GLOBAL_TEST_SCALE = 5
        changed = executor.execute({"value": 3})
        assert changed.artifacts["global"] == 15
        assert changed.nodes["global"]["status"] == "built"
        assert changed.metrics["global_snapshots"]["global"] == ["GLOBAL_TEST_SCALE"]
    finally:
        GLOBAL_TEST_SCALE = original


def test_dynamic_trace_matches_direct_for_numpy_outputs(tmp_path):
    graph = DependencyGraph([
        Producer("array", lambda config, inputs: np.arange(config["size"]),
                 reads=("size",), implementation="dynamic-array-v1")])
    executor = DynamicDependencyTraceExecutor(
        graph, ArtifactStore(tmp_path / "dynamic-array"), "phase2-test")
    executor.execute({"size": 3})
    candidate = executor.execute({"size": 5})
    reference = DirectNativeExecutor(graph, "phase2-test").execute({"size": 5})
    assert not compare_runs(reference, candidate)["inconsistent_run"]


def test_sinter_native_existing_results_resume_and_task_identity(tmp_path):
    import stim
    from tcad_incremental.baselines import collect_native, make_task

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.002)
    task = make_task(circuit, {"case": "base"})
    resume = tmp_path / "sinter.csv"
    first = collect_native([task], 32, resume)
    assert len(first["stats"]) == 1
    assert first["stats"][0]["shots"] == 32
    resumed = collect_native([task], 32, resume)
    assert resumed["stats"][0]["shots"] == 32
    assert resumed["stats"][0]["strong_id"] == first["stats"][0]["strong_id"]
    increased = collect_native([task], 64, resume)
    assert increased["stats"][0]["shots"] == 64
    changed_circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.003)
    changed_task = make_task(changed_circuit, {"case": "base"})
    changed = collect_native([changed_task], 64, tmp_path / "changed.csv", [resume])
    new_rows = [stat for stat in changed["stats"]
                if stat["strong_id"] != first["stats"][0]["strong_id"]]
    assert len(new_rows) == 1
    assert new_rows[0]["shots"] == 64
    assert any(stat["strong_id"] == first["stats"][0]["strong_id"] for stat in changed["stats"])
    assert increased["intermediate_artifact_reuse"] == "not exposed by this task-level interface"


def test_round_fragment_reuse_validates_circuit_and_rejects_nonperiodic_dem():
    import stim
    from tcad_incremental.baselines import extend_circuit_round_block, learn_exact_dem_cycle

    def circuit(rounds):
        return stim.Circuit.generated(
            "surface_code:rotated_memory_z", distance=3, rounds=rounds,
            after_clifford_depolarization=0.001)

    extended = extend_circuit_round_block(circuit(3), 3, 5)
    assert extended == circuit(5)
    with pytest.raises(ValueError, match="no exact native instruction cycle"):
        learn_exact_dem_cycle(
            circuit(2).detector_error_model(decompose_errors=True),
            circuit(3).detector_error_model(decompose_errors=True))
