from __future__ import annotations

import pytest
import stim

from tcad_incremental import ArtifactStore, DependencyGraph, IncrementalEngine, Producer, compare_runs, full_rerun
from tcad_incremental.serialization import artifact_digest, artifact_equal, dump_artifact, load_artifact
from tcad_incremental.stim_codec import _decode_gate_target, _encode_gate_target


def measurement_circuit(axis: str, inverted: bool = True) -> stim.Circuit:
    prefix = "!" if inverted else ""
    return stim.Circuit(f"X 0\nMPP {prefix}{axis}0*Z1")


@pytest.mark.parametrize("axis", "XYZ")
@pytest.mark.parametrize("inverted", [False, True])
def test_pauli_axis_and_inversion_roundtrip_with_native_equality(axis, inverted):
    circuit = measurement_circuit(axis, inverted)
    restored = load_artifact(dump_artifact(circuit))
    assert restored == circuit
    assert artifact_equal(restored, circuit)


def test_pauli_axis_inversion_combinations_have_unique_identities():
    circuits = [measurement_circuit(axis, inverted) for axis in "XYZ" for inverted in (False, True)]
    assert len({artifact_digest(circuit) for circuit in circuits}) == len(circuits)
    for index, left in enumerate(circuits):
        for right in circuits[index + 1:]:
            assert left != right
            assert not artifact_equal(left, right)


def test_native_gate_target_roundtrip_covers_base_types_and_inversion():
    targets = [stim.GateTarget(3), stim.target_inv(3), stim.target_rec(-2),
               stim.target_sweep_bit(4), stim.target_combiner()]
    targets += [stim.GateTarget(f"{'!' if inverted else ''}{axis}2")
                for axis in "XYZ" for inverted in (False, True)]
    for target in targets:
        restored = _decode_gate_target(_encode_gate_target(target))
        assert restored == target


def measurement_graph() -> DependencyGraph:
    return DependencyGraph([
        Producer(
            "circuit", lambda config, inputs: measurement_circuit(config["axis"]),
            reads=("axis",), implementation="measurement-axis-circuit-v1"),
        Producer(
            "measurement", lambda config, inputs: inputs["circuit"].reference_sample(),
            predecessors=("circuit",), implementation="measurement-reference-v1"),
    ])


def test_complete_dependency_axis_change_and_revisit_never_reuse_wrong_measurement(tmp_path):
    graph = measurement_graph()
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "target-semantics-env")
    initial = engine.execute({"axis": "X"})
    changed = engine.execute({"axis": "Z"})
    reference = full_rerun(graph, {"axis": "Z"}, tmp_path / "reference-z", "target-semantics-env")
    assert initial.artifacts["measurement"].item() is True
    assert changed.artifacts["measurement"].item() is False
    assert changed.nodes["measurement"]["status"] == "built"
    assert not compare_runs(reference, changed)["inconsistent_run"]
    revisited = engine.execute({"axis": "X"})
    revisit_reference = full_rerun(
        graph, {"axis": "X"}, tmp_path / "reference-x", "target-semantics-env")
    assert all(node["status"] == "reused" for node in revisited.nodes.values())
    assert revisited.artifacts["measurement"].item() is True
    assert not compare_runs(revisit_reference, revisited)["inconsistent_run"]


def tagged_dem() -> stim.DetectorErrorModel:
    return stim.DetectorErrorModel(
        "repeat[outer] 2 {\n"
        " error[fault](0.0123456789) D0\n"
        " repeat[inner] 3 {\n"
        "  error(0.0987654321) D1 L0\n"
        " }\n"
        "}")


def test_tagged_nested_dem_repeat_roundtrip_uses_native_equality():
    original = tagged_dem()
    restored = load_artifact(dump_artifact(original))
    assert restored == original
    assert artifact_equal(restored, original)
    assert "repeat[outer]" in str(restored)
    assert "repeat[inner]" in str(restored)


def test_dem_repeat_tags_change_identity_and_native_equality():
    tagged = tagged_dem()
    untagged = stim.DetectorErrorModel(str(tagged).replace("repeat[outer]", "repeat").replace("repeat[inner]", "repeat"))
    assert tagged != untagged
    assert not artifact_equal(tagged, untagged)
    assert artifact_digest(tagged) != artifact_digest(untagged)


def test_unrepresentable_stim_target_triggers_dynamic_conservative_closure(tmp_path, monkeypatch):
    from tcad_incremental.errors import ArtifactRepresentationError
    import tcad_incremental.stim_codec as codec

    def unsupported_target(target):
        raise ArtifactRepresentationError("Injected unsupported future target")

    monkeypatch.setattr(codec, "_encode_gate_target", unsupported_target)
    producers = list(measurement_graph().producers.values())
    producers.append(Producer(
        "independent", lambda config, inputs: 7, implementation="independent-target-test-v1"))
    graph = DependencyGraph(producers)
    store = ArtifactStore(tmp_path / "incremental")
    engine = IncrementalEngine(graph, store, "unrepresented-env")
    for index, axis in enumerate(("X", "Z", "X")):
        candidate = engine.execute({"axis": axis})
        reference = full_rerun(
            measurement_graph(), {"axis": axis}, tmp_path / f"reference-{index}", "unrepresented-env")
        candidate_measurement = candidate.artifacts["measurement"]
        reference_measurement = reference.artifacts["measurement"]
        assert (candidate_measurement == reference_measurement).all()
        assert candidate.nodes["circuit"]["status"] == "forced-rebuild"
        assert candidate.nodes["circuit"]["storage_scope"] == "run_memory_unrepresented"
        assert candidate.nodes["circuit"]["representation_error"] == "Injected unsupported future target"
        assert candidate.nodes["measurement"]["status"] == "forced-rebuild"
        assert candidate.nodes["measurement"]["storage_scope"] == "run_isolated"
        assert candidate.metrics["unrepresented_nodes"] == 1
        assert candidate.metrics["dynamic_conservative_nodes"] == 2
        assert candidate.metrics["run_isolated_nodes"] == 1
        if index:
            assert candidate.nodes["independent"]["status"] == "reused"
    assert len(list(store.entries.glob("*.cache"))) == 1
