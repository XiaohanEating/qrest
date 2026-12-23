from __future__ import annotations

import numpy as np
import pytest

from tcad_incremental import ArtifactStore, IncrementalEngine, compare_runs, full_rerun
from tcad_incremental.baselines import DirectNativeExecutor
from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION, make_quits_memory_graph


def quits_config(**changes):
    result = dict(DEFAULT_QUITS_CONFIGURATION)
    result.update(changes)
    return result


def test_quits_bb_bposd_persistent_sampling_increase_matches_full_rerun(tmp_path):
    graph = make_quits_memory_graph()
    initial = quits_config(decoder="BP-OSD", decompose_errors=False, shots=8)
    increased = quits_config(decoder="BP-OSD", decompose_errors=False, shots=16)
    engine = IncrementalEngine(graph, ArtifactStore(tmp_path / "incremental"), "quits-test")
    engine.execute(initial)
    candidate = engine.execute(increased)
    reference = full_rerun(graph, increased, tmp_path / "reference", "quits-test")
    assert candidate.nodes["code"]["status"] == "reused"
    assert candidate.nodes["circuit"]["status"] == "reused"
    assert candidate.nodes["dem"]["status"] == "reused"
    assert candidate.nodes["samples"]["status"] == "built"
    assert not compare_runs(reference, candidate)["inconsistent_run"]


@pytest.mark.parametrize("family", ["HGP", "QLP"])
def test_quits_pymatching_families_match_direct(tmp_path, family):
    graph = make_quits_memory_graph()
    configuration = quits_config(code=family, shots=8)
    direct = DirectNativeExecutor(graph, "quits-test").execute(configuration)
    reference = full_rerun(graph, configuration, tmp_path / "reference", "quits-test")
    assert not compare_runs(direct, reference)["inconsistent_run"]
    assert direct.artifacts["predictions"].shape[0] == 8


def test_quits_bposd_repeated_direct_runs_control_decoder_randomness():
    graph = make_quits_memory_graph()
    configuration = quits_config(decoder="BP-OSD", decompose_errors=False, shots=16)
    first = DirectNativeExecutor(graph, "quits-test").execute(configuration)
    second = DirectNativeExecutor(graph, "quits-test").execute(configuration)
    assert np.array_equal(first.artifacts["predictions"], second.artifacts["predictions"])


def test_quits_bb_pymatching_compatibility_failure_is_not_silently_ignored():
    graph = make_quits_memory_graph()
    configuration = quits_config(code="BB", decoder="PyMatching", decompose_errors=True, shots=8)
    with pytest.raises(ValueError, match="decompose errors"):
        DirectNativeExecutor(graph, "quits-test").execute(configuration)
