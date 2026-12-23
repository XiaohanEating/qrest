"""Real Stim decoder-mode change reached through an indirect config helper."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import pymatching
import stim

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tcad_incremental.engine import IncrementalEngine
from tcad_incremental.evidence import DependencyGraph, Producer
from tcad_incremental.observed import ObservedExecutor
from tcad_incremental.serialization import artifact_digest
from tcad_incremental.store import ArtifactStore

OUT = ROOT / "research/tcad-incremental-2026-12-20/results/controlled-repair-close-loop-v2/indirect-decoder.json"
ENV = f"python={sys.version_info.major}.{sys.version_info.minor};stim={stim.__version__};pymatching={pymatching.__version__}"


def read_decoder_mode(config: dict) -> str:
    return config.get("decoder_mode")


def circuit(config: dict, inputs: dict):
    return stim.Circuit.generated("surface_code:rotated_memory_z", distance=3,
                                  rounds=3, after_clifford_depolarization=config["noise"])


def dem(config: dict, inputs: dict):
    return inputs["circuit"].detector_error_model(decompose_errors=True)


def samples(config: dict, inputs: dict):
    return inputs["circuit"].compile_detector_sampler(seed=config["seed"]).sample(
        shots=config["shots"], separate_observables=True
    )


def decode(config: dict, inputs: dict):
    # The dependency is accessed by a helper. The producer's declared reads are
    # intentionally empty to model a source-audit miss.
    selected = read_decoder_mode(config)
    detectors, _ = inputs["samples"]
    if selected == "matching":
        matcher = pymatching.Matching.from_detector_error_model(inputs["dem"])
        return np.asarray([matcher.decode(row) for row in detectors], dtype=np.uint8)
    if selected == "zero":
        return np.zeros((len(detectors), inputs["dem"].num_observables), dtype=np.uint8)
    raise ValueError(selected)


def summary(config: dict, inputs: dict):
    _, observed = inputs["samples"]
    failures = np.any(observed != inputs["decode"], axis=1).astype(np.uint8)
    return {"failures": failures, "count": int(failures.sum())}


def graph() -> DependencyGraph:
    return DependencyGraph([
        Producer("circuit", circuit, reads=("noise",)),
        Producer("dem", dem, predecessors=("circuit",)),
        Producer("samples", samples, predecessors=("circuit",), reads=("seed", "shots"), stochastic=True),
        Producer("decode", decode, predecessors=("dem", "samples"), reads=()),
        Producer("summary", summary, predecessors=("samples", "decode")),
    ])


def direct(config: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="tcad-decoder-direct-") as tmp:
        return IncrementalEngine(graph(), ArtifactStore(Path(tmp) / "store"), ENV).execute(
            config, reuse=False
        )


def main() -> None:
    config_zero = {"noise": 0.01, "shots": 256, "seed": 701, "decoder_mode": "zero"}
    config_matching = {**config_zero, "decoder_mode": "matching"}
    with tempfile.TemporaryDirectory(prefix="tcad-indirect-decoder-") as tmp:
        executor = ObservedExecutor(graph(), Path(tmp) / "cache", ENV, enabled=True)
        baseline = executor.execute(config_zero, repair_on_alert=True)
        changed = executor.execute(config_matching, repair_on_alert=True)
    reference = direct(config_matching)
    result_hash = artifact_digest(changed.artifacts["summary"])
    reference_hash = artifact_digest(reference.artifacts["summary"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "stim": stim.__version__, "pymatching": pymatching.__version__},
        "configuration_change": {"from": "zero", "to": "matching"},
        "shots": 256,
        "baseline_zero_count": baseline.artifacts["summary"]["count"],
        "observed_reads_on_decoder": baseline.provenance["decode"].get("observed_reads"),
        "changed_pre_repair_audit": changed.metrics["pre_repair_audit"],
        "forced_nodes": changed.metrics["repair_forced_nodes"],
        "repair_attempts": changed.metrics["repair_attempts"],
        "repaired_error_count": changed.artifacts["summary"]["count"],
        "direct_error_count": reference.artifacts["summary"]["count"],
        "repaired_matches_direct": result_hash == reference_hash,
        "elapsed_s": changed.metrics["total_wall_s"],
        "result_sha256": result_hash,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
