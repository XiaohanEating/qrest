from __future__ import annotations

import os
import random

import pytest

from tcad_incremental import (
    ArtifactStore,
    CacheConflictError,
    DependencyEvidence,
    DependencyGraph,
    EvidenceState,
    IncrementalEngine,
    Producer,
    UnresolvedAccess,
    audit_provenance,
    compare_runs,
    full_rerun,
)


def producer(name, function, reads=(), predecessors=(), **kwargs):
    return Producer(name, function, reads=reads, predecessors=predecessors,
                    implementation=f"{name}-test-v1", **kwargs)


def test_projection_reuse_and_historical_revisit(tmp_path):
    graph = DependencyGraph([
        producer("source", lambda config, inputs: config["x"] * 2, reads=("x",)),
        producer("scaled", lambda config, inputs: inputs["source"] * config["scale"],
                 reads=("scale",), predecessors=("source",)),
        producer("label", lambda config, inputs: config["label"], reads=("label",)),
    ])
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "store"), "test-env")
    first = engine.execute({"x": 2, "scale": 3, "label": "a"})
    changed_label = engine.execute({"x": 2, "scale": 3, "label": "b"})
    assert changed_label.nodes["source"]["status"] == "reused"
    assert changed_label.nodes["scaled"]["status"] == "reused"
    assert changed_label.nodes["label"]["status"] == "built"
    changed_x = engine.execute({"x": 4, "scale": 3, "label": "b"})
    assert changed_x.nodes["source"]["status"] == "built"
    assert changed_x.nodes["scaled"]["status"] == "built"
    assert changed_x.nodes["label"]["status"] == "reused"
    revisited = engine.execute({"x": 2, "scale": 3, "label": "a"})
    assert all(node["status"] == "reused" for node in revisited.nodes.values())
    assert revisited.artifacts == first.artifacts


def test_persistent_reload_uses_disk_artifacts(tmp_path):
    graph = DependencyGraph([
        producer("value", lambda config, inputs: {"value": config["value"]}, reads=("value",))])
    store = ArtifactStore(tmp_path / "store")
    first = IncrementalEngine(graph, store, "test-env").execute({"value": 7})
    second = IncrementalEngine(graph, store, "test-env").execute({"value": 7})
    assert first.nodes["value"]["status"] == "built"
    assert second.nodes["value"]["status"] == "reused"
    assert second.artifacts == first.artifacts
    assert first.metrics["cold_start"] is True
    assert second.metrics["cold_start"] is False
    assert second.metrics["store"]["bytes_read"] > 0


def test_missing_dependency_is_stale_and_provenance_audit_detects_it(tmp_path):
    graph = DependencyGraph([
        producer("circuit", lambda config, inputs: config["distance"] * config["noise"],
                 reads=("distance",))])
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "store"), "test-env")
    old = {"distance": 3, "noise": 1}
    new = {"distance": 3, "noise": 5}
    engine.execute(old)
    stale = engine.execute(new)
    reference = full_rerun(graph, new, tmp_path / "reference", "test-env")
    assert stale.artifacts["circuit"] == 3
    assert reference.artifacts["circuit"] == 15
    assert compare_runs(reference, stale)["inconsistent_nodes"] == ["circuit"]
    audit = audit_provenance(stale, {"circuit": ("distance", "noise")})
    assert audit["mismatch_count"] == 1
    assert audit["mismatches"][0]["coordinate"] == "noise"


def test_unresolved_and_conflicting_dependencies_force_full_downstream_closure(tmp_path):
    for unresolved, evidence in [
        ((UnresolvedAccess("helper", "unknown global read"),), {}),
        ((), {"coordinate_evidence": {
            "x": DependencyEvidence(EvidenceState.CONFLICTING, "source and trace differ")}}),
    ]:
        graph = DependencyGraph([
            producer("affected", lambda config, inputs: config["x"], reads=("x",),
                     unresolved_accesses=unresolved, **evidence),
            producer("downstream", lambda config, inputs: inputs["affected"] + 1,
                     predecessors=("affected",)),
            producer("independent", lambda config, inputs: 4),
        ])
        engine = IncrementalEngine(graph, ArtifactStore(tmp_path / str(len(unresolved))), "test-env")
        engine.execute({"x": 3})
        result = engine.execute({"x": 3})
        assert result.nodes["affected"]["status"] == "forced-rebuild"
        assert result.nodes["downstream"]["status"] == "forced-rebuild"
        assert result.nodes["independent"]["status"] == "reused"
        assert result.nodes["affected"]["reason"] == "unresolved_or_conflicting_dependency"


def test_sampling_changes_preserve_deterministic_artifacts_and_regenerate_all_samples(tmp_path):
    def sample(config, inputs):
        rng = random.Random(config["seed"])
        return {"shots": config["shots"], "values": [rng.random() for _ in range(config["shots"])]}

    graph = DependencyGraph([
        producer("circuit", lambda config, inputs: config["noise"] * 10, reads=("noise",)),
        producer("samples", sample, reads=("shots", "seed"), predecessors=("circuit",),
                 stochastic=True),
        producer("summary", lambda config, inputs: sum(inputs["samples"]["values"]),
                 predecessors=("samples",)),
    ])
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "store"), "test-env")
    engine.execute({"noise": 2, "shots": 4, "seed": 7})
    more = engine.execute({"noise": 2, "shots": 9, "seed": 7})
    assert more.nodes["circuit"]["status"] == "reused"
    assert more.nodes["samples"]["status"] == "built"
    assert more.nodes["summary"]["status"] == "built"
    assert more.artifacts["samples"]["shots"] == 9
    assert len(more.artifacts["samples"]["values"]) == 9
    new_seed = engine.execute({"noise": 2, "shots": 9, "seed": 11})
    assert new_seed.nodes["circuit"]["status"] == "reused"
    assert new_seed.nodes["samples"]["status"] == "built"
    assert new_seed.artifacts["samples"]["values"] != more.artifacts["samples"]["values"]


def test_full_rerun_is_independent_and_cost_fields_are_complete(tmp_path):
    graph = DependencyGraph([
        producer("value", lambda config, inputs: config["value"] + 1, reads=("value",))])
    config = {"value": 8}
    incremental = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "test-env")
    incremental.execute(config)
    warm = incremental.execute(config)
    reference = full_rerun(graph, config, tmp_path / "reference", "test-env")
    assert reference.nodes["value"]["status"] == "built"
    assert reference.nodes["value"]["reason"] == "full_rerun"
    assert not compare_runs(reference, warm)["inconsistent_run"]
    with pytest.raises(ValueError, match="empty artifact store"):
        full_rerun(graph, config, tmp_path / "reference", "test-env")
    for field in ("total_wall_s", "total_cpu_s", "peak_rss_bytes", "stages", "store"):
        assert field in warm.metrics
    assert set(warm.metrics["stages"]) == {"audit", "validation", "lookup", "execution", "storage"}
    if os.name == "nt":
        assert warm.metrics["peak_rss_bytes"] > 0


def test_forced_rebuild_isolates_uncontrolled_output_changes(tmp_path):
    calls = {"count": 0}

    def unstable(config, inputs):
        calls["count"] += 1
        return calls["count"]

    graph = DependencyGraph([producer("unstable", unstable, reads=("x",))])
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "store"), "test-env")
    first = engine.execute({"x": 1})
    shared_artifact = first.artifacts["unstable"]

    second = engine.execute({"x": 1}, force_nodes={"unstable"})

    assert second.artifacts["unstable"] != shared_artifact
    assert second.nodes["unstable"]["status"] == "forced-rebuild"
    assert second.nodes["unstable"]["storage_scope"] == "run_isolated"
    assert engine.store.load(first.nodes["unstable"]["cache_key"]).value == shared_artifact


def test_shared_cache_still_rejects_conflicting_artifacts(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    store.put("same-key", 1, {"source": "test"})
    with pytest.raises(CacheConflictError):
        store.put("same-key", 2, {"source": "test"})


def test_cycles_are_rejected():
    graph = [producer("a", lambda config, inputs: 1, predecessors=("b",)),
             producer("b", lambda config, inputs: 1, predecessors=("a",))]
    with pytest.raises(ValueError, match="cycle"):
        DependencyGraph(graph)


def test_unresolved_hidden_input_changes_complete_with_run_isolated_storage(tmp_path):
    hidden = producer(
        "hidden", lambda config, inputs: config["distance"] * config["noise"],
        reads=("distance",),
        unresolved_accesses=(UnresolvedAccess("global_noise", "unknown configuration source"),))
    downstream = producer(
        "downstream", lambda config, inputs: inputs["hidden"] + 1, predecessors=("hidden",))
    independent = producer("independent", lambda config, inputs: 10)
    candidate_graph = DependencyGraph([hidden, downstream, independent])
    reference_hidden = producer(
        "hidden", lambda config, inputs: config["distance"] * config["noise"],
        reads=("distance", "noise"))
    reference_graph = DependencyGraph([reference_hidden, downstream, independent])
    store = ArtifactStore(tmp_path / "store")
    engine = IncrementalEngine(candidate_graph, store, "test-env")
    configurations = [
        {"distance": 3, "noise": 1},
        {"distance": 3, "noise": 5},
        {"distance": 3, "noise": 5},
        {"distance": 3, "noise": 1},
    ]
    run_ids = set()
    for index, config in enumerate(configurations):
        candidate = engine.execute(config)
        reference = full_rerun(
            reference_graph, config, tmp_path / f"reference-{index}", "test-env")
        assert not compare_runs(reference, candidate)["inconsistent_run"]
        assert candidate.nodes["hidden"]["status"] == "forced-rebuild"
        assert candidate.nodes["downstream"]["status"] == "forced-rebuild"
        assert candidate.nodes["hidden"]["storage_scope"] == "run_isolated"
        assert candidate.nodes["downstream"]["storage_scope"] == "run_isolated"
        assert candidate.metrics["run_isolated_nodes"] == 2
        assert candidate.metrics["run_id"] not in run_ids
        run_ids.add(candidate.metrics["run_id"])
        if index:
            assert candidate.nodes["independent"]["status"] == "reused"
        for name in ("hidden", "downstream"):
            record = candidate.nodes[name]
            isolated_path = store.root / "runs" / record["run_id"] / "entries" / f"{record['cache_key']}.cache"
            assert isolated_path.is_file()
    assert len(list(store.entries.glob("*.cache"))) == 1
    assert len(run_ids) == len(configurations)
