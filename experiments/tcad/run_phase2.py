from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import stim

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental import ArtifactStore, IncrementalEngine, Producer, compare_runs, full_rerun
from tcad_incremental.baselines import (
    DirectNativeExecutor,
    DynamicDependencyTraceExecutor,
    JoblibMemoryExecutor,
    WholeConfigurationCacheExecutor,
    collect_native,
    extend_circuit_round_block,
    learn_exact_dem_cycle,
    make_task,
)
from tcad_incremental.evidence import DependencyEvidence, DependencyGraph, EvidenceState
from tcad_incremental.serialization import dump_artifact
from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION, make_stim_memory_graph

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/phase2"


def config(**changes):
    result = dict(DEFAULT_CONFIGURATION)
    result.update(changes)
    return result


def evidence_graph() -> DependencyGraph:
    graph = make_stim_memory_graph("complete")
    source = DependencyEvidence(EvidenceState.SOURCE_DERIVED, "Checked Stim/PyMatching call interface")
    producers = []
    for original in graph.producers.values():
        producers.append(Producer(
            original.name, original.produce, reads=original.reads,
            predecessors=original.predecessors, implementation=original.implementation,
            contract=original.contract,
            coordinate_evidence={name: source for name in original.reads},
            predecessor_evidence={name: source for name in original.predecessors},
            unresolved_accesses=original.unresolved_accesses, stochastic=original.stochastic))
    return DependencyGraph(producers)


def source_records():
    files = set((SRC / "tcad_incremental").rglob("*.py"))
    files.update(HERE.glob("*.py"))
    files.add(RESEARCH / "scripts" / "verify_phase2.py")
    return [{
        "path": path.relative_to(PROJECT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } for path in sorted(files)]


def logical_summary(result):
    summary = result.artifacts["logical_failure"]
    return {key: summary[key] for key in (
        "errors", "shots", "logical_failure_rate", "wilson95_low", "wilson95_high")}


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "stim", "pymatching", "sinter", "joblib")},
    }
    env_id = ";".join(f"{name}={version}" for name, version in environment["packages"].items())
    configurations = [
        config(shots=64), config(shots=64),
        config(shots=64, physical_error_rate=0.05),
        config(shots=128, physical_error_rate=0.05),
        config(shots=128, physical_error_rate=0.05, sampler_seed=11),
        config(shots=64),
    ]
    complete = make_stim_memory_graph("complete")
    direct = DirectNativeExecutor(complete, env_id)
    executors = {
        "whole_configuration": WholeConfigurationCacheExecutor(
            complete, ArtifactStore(OUT / "stores" / "whole"), env_id),
        "joblib_memory": JoblibMemoryExecutor(complete, OUT / "stores" / "joblib", env_id),
        "declared_dag": IncrementalEngine(
            complete, ArtifactStore(OUT / "stores" / "declared"), env_id),
        "curated_dag": IncrementalEngine(
            complete, ArtifactStore(OUT / "stores" / "curated"), env_id),
        "dynamic_trace": DynamicDependencyTraceExecutor(
            complete, ArtifactStore(OUT / "stores" / "dynamic"), env_id),
        "ours": IncrementalEngine(
            evidence_graph(), ArtifactStore(OUT / "stores" / "ours"), env_id),
        "declared_missing_noise": IncrementalEngine(
            make_stim_memory_graph("missing_noise"),
            ArtifactStore(OUT / "stores" / "missing"), env_id),
    }
    methods = {name: {"steps": []} for name in ("direct_native", "full_rerun_materialized", *executors)}
    for index, configuration in enumerate(configurations):
        direct_result = direct.execute(configuration)
        runs = {"direct_native": direct_result}
        runs["full_rerun_materialized"] = full_rerun(
            complete, configuration, OUT / "stores" / "full" / str(index), env_id)
        for name, executor in executors.items():
            runs[name] = executor.execute(configuration)
        for name, result in runs.items():
            comparison = compare_runs(direct_result, result)
            raw_path = OUT / "raw" / name / f"step-{index:02d}.npz"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                raw_path,
                observables=result.artifacts["samples"]["observables"],
                predictions=result.artifacts["predictions"],
                failures=result.artifacts["logical_failure"]["failures"],
            )
            methods[name]["steps"].append({
                "step": index, "configuration": configuration,
                "metrics": result.metrics, "nodes": result.nodes,
                "comparison": comparison,
                "logical_failure": logical_summary(result),
                "raw_file": raw_path.relative_to(OUT).as_posix(),
            })
    for name, method in methods.items():
        steps = method["steps"]
        method["total_wall_s"] = sum(step["metrics"]["total_wall_s"] for step in steps)
        method["total_cpu_s"] = sum(step["metrics"]["total_cpu_s"] for step in steps)
        method["inconsistent_runs"] = sum(step["comparison"]["inconsistent_run"] for step in steps)
        method["dem_only_inconsistencies"] = sum(
            step["comparison"]["inconsistent_nodes"] == ["dem"] for step in steps)
        method["scientific_output_mismatches"] = sum(
            not step["comparison"]["artifact_equality"]["logical_failure"] for step in steps)
        method["reused_nodes"] = sum(
            sum(node["status"] == "reused" for node in step["nodes"].values()) for step in steps)
        method["wall_to_direct_ratio"] = method["total_wall_s"] / methods["direct_native"]["total_wall_s"]

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.001)
    fresh_long = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=5,
        after_clifford_depolarization=0.001)
    extended = extend_circuit_round_block(circuit, 3, 5)
    dem_error = None
    try:
        learn_exact_dem_cycle(
            circuit.detector_error_model(decompose_errors=True),
            fresh_long.detector_error_model(decompose_errors=True))
    except ValueError as exc:
        dem_error = str(exc)
    dem_dir = OUT / "raw" / "dem_segments"
    dem_dir.mkdir(parents=True, exist_ok=True)
    (dem_dir / "extended-circuit.artifact").write_bytes(dump_artifact(extended))
    (dem_dir / "fresh-circuit.artifact").write_bytes(dump_artifact(fresh_long))
    dem_segments = {
        "circuit_native_equal": extended == fresh_long,
        "dem_cycle_rejected": dem_error is not None,
        "dem_error": dem_error,
        "implementation": "Adapted Stim native repeat-fragment evaluation",
        "fallback": "Full DEM reconstruction when exact native cycle validation fails",
    }

    task = make_task(circuit, {"case": "phase2"})
    resume = OUT / "sinter" / "resume.csv"
    sinter_first = collect_native([task], 32, resume)
    sinter_resume = collect_native([task], 32, resume)
    sinter_more = collect_native([task], 64, resume)
    sinter_record = {
        "first": sinter_first, "resumed": sinter_resume, "increased": sinter_more,
        "exact_resume_verified": (
            sinter_resume["stats"][0]["strong_id"] == sinter_first["stats"][0]["strong_id"]
            and sinter_resume["stats"][0]["shots"] == 32),
        "increase_verified": sinter_more["stats"][0]["shots"] == 64,
    }
    acceptance = {
        "direct_has_no_archive": all(
            step["metrics"]["store"]["footprint_bytes"] == 0
            for step in methods["direct_native"]["steps"]),
        "materialized_and_dag_methods_match_direct": all(
            methods[name]["inconsistent_runs"] == 0
            for name in ("full_rerun_materialized", "whole_configuration", "declared_dag",
                         "curated_dag", "dynamic_trace", "ours")),
        "joblib_only_dem_artifact_differs": (
            methods["joblib_memory"]["dem_only_inconsistencies"] > 0
            and all(step["comparison"]["inconsistent_nodes"] in ([], ["dem"])
                    for step in methods["joblib_memory"]["steps"])
            and methods["joblib_memory"]["scientific_output_mismatches"] == 0),
        "missing_noise_control_has_scientific_mismatch": (
            methods["declared_missing_noise"]["scientific_output_mismatches"] > 0),
        "sinter_native_resume_works": sinter_record["exact_resume_verified"]
            and sinter_record["increase_verified"],
        "round_circuit_fragment_matches": dem_segments["circuit_native_equal"],
        "invalid_dem_splice_rejected": dem_segments["dem_cycle_rejected"],
    }
    report = {
        "metadata": {
            "experiment": "Phase 2 native baselines and fair execution semantics",
            "protocol": "research/tcad-incremental-2026-12-20/phase2-protocol.md",
            "protocol_sha256": hashlib.sha256((RESEARCH / "phase2-protocol.md").read_bytes()).hexdigest(),
            "environment": environment,
            "source_files": source_records(),
            "performance_scope": "Fixed development sequence; confirmatory statistics reserved for Phase 4",
        },
        "methods": methods,
        "dem_segments": dem_segments,
        "sinter": sinter_record,
        "acceptance": acceptance,
    }
    (OUT / "phase2-results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUT), "acceptance": acceptance,
        "methods": {name: {
            "wall_s": method["total_wall_s"], "ratio": method["wall_to_direct_ratio"],
            "inconsistent_runs": method["inconsistent_runs"],
            "dem_only": method["dem_only_inconsistencies"],
            "reused_nodes": method["reused_nodes"],
        } for name, method in methods.items()},
    }, indent=2))
    return 0 if all(acceptance.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
