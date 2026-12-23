from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from run_phase3 import perturbations
from tcad_incremental import ArtifactStore, IncrementalEngine, UnresolvedAccess, audit_provenance, compare_runs, full_rerun
from tcad_incremental.baselines import DirectNativeExecutor, DynamicDependencyTraceExecutor
from tcad_incremental.engine import RunResult
from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION, make_quits_memory_graph
from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION, make_stim_memory_graph

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/phase4"


def graph_for(project):
    return make_stim_memory_graph() if project == "Stim" else make_quits_memory_graph()


def required_reads(project):
    graph = graph_for(project)
    result = {}
    for name in graph.topological_order:
        producer = graph.producers[name]
        coordinates = set(producer.reads)
        for predecessor in producer.predecessors:
            coordinates.update(result[predecessor])
        result[name] = tuple(sorted(coordinates))
    return result


def dependency_evaluation(phase3):
    truth = phase3["ground_truth"]["g1"]["rows"]
    truth_pairs = {(row["project"], row["producer"], row["coordinate"]) for row in truth}
    visible = set()
    ours = set()
    dynamic = set()
    for project in ("Stim", "Quits"):
        graph = graph_for(project)
        ours.update({(project, name, coordinate) for name, producer in graph.producers.items()
                     for coordinate in producer.reads})
        visible.update({(project, name, coordinate) for name, producer in graph.producers.items()
                        for coordinate in producer.reads
                        if not (project == "Quits" and name == "circuit" and coordinate == "noise")})
    for anchor in phase3["ground_truth"]["g2"]:
        for row in anchor["rows"]:
            dynamic.update({(anchor["project"], row["producer"], coordinate)
                            for coordinate in row["configuration_reads"]})
    methods = {"visible_declared": visible, "dynamic_trace": dynamic, "ours": ours}
    results = {}
    for name, predicted in methods.items():
        for project in ("Stim", "Quits"):
            project_truth = {row for row in truth_pairs if row[0] == project}
            project_predicted = {row for row in predicted if row[0] == project}
            tp = len(project_truth & project_predicted)
            fp = len(project_predicted - project_truth)
            fn = len(project_truth - project_predicted)
            results[f"{project}:{name}"] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "fnr": fn / (tp + fn) if tp + fn else None,
                "false_negatives": sorted(project_truth - project_predicted),
            }
    return results


def changed_configuration(project, base, coordinates):
    changes = dict(perturbations(project, base))
    result = dict(base)
    for coordinate in coordinates:
        if coordinate in changes:
            result = changes[coordinate]
    if not coordinates:
        coordinate = "noise" if project == "Quits" else "physical_error_rate"
        result = dict(perturbations(project, base))[coordinate]
    return result


def fault_graph(project, producer_name, coordinates, unresolved=False):
    graph = graph_for(project)
    producers = []
    for producer in graph.producers.values():
        if producer.name == producer_name:
            accesses = producer.unresolved_accesses
            if unresolved:
                accesses += (UnresolvedAccess(f"fault:{producer_name}", "Systematic unresolved dependency"),)
            producers.append(replace(
                producer, reads=tuple(name for name in producer.reads if name not in coordinates),
                unresolved_accesses=accesses))
        else:
            producers.append(producer)
    return type(graph)(producers)


def base_configuration(project, split):
    if project == "Stim":
        return dict(DEFAULT_CONFIGURATION, distance=5 if split == "holdout" else 3, shots=32)
    return dict(DEFAULT_QUITS_CONFIGURATION,
                code="QLP" if split == "holdout" else "BB",
                decoder="PyMatching" if split == "holdout" else "BP-OSD",
                decompose_errors=split == "holdout", shots=8)


def stale_injection(project, artifact, base, changed):
    graph = graph_for(project)
    old = full_rerun(graph, base, OUT / "rq-stores" / f"stale-{project}-{artifact}-old", "stale-old")
    reference = full_rerun(
        graph, changed, OUT / "rq-stores" / f"stale-{project}-{artifact}-reference", "stale-reference")
    artifacts = dict(reference.artifacts)
    provenance = dict(reference.provenance)
    nodes = dict(reference.nodes)
    artifacts[artifact] = old.artifacts[artifact]
    provenance[artifact] = old.provenance[artifact]
    if artifact == "circuit":
        artifacts["dem"] = graph.producers["dem"].produce(changed, {"circuit": artifacts["circuit"]})
        artifacts["samples"] = graph.producers["samples"].produce(changed, {"circuit": artifacts["circuit"]})
    inputs = {"dem": artifacts["dem"], "samples": artifacts["samples"]}
    artifacts["predictions"] = graph.producers["predictions"].produce(changed, inputs)
    artifacts["logical_failure"] = graph.producers["logical_failure"].produce(
        changed, {"predictions": artifacts["predictions"], "samples": artifacts["samples"]})
    candidate = RunResult("stale_injection", "stale", changed, artifacts, provenance, nodes, {})
    comparison = compare_runs(reference, candidate)
    audit = audit_provenance(candidate, required_reads(project))
    return candidate, reference, comparison, audit


def main() -> int:
    phase3 = json.loads((RESEARCH / "results/phase3/phase3-results.json").read_text(encoding="utf-8"))
    dependency = dependency_evaluation(phase3)
    faults = []
    for index, fault in enumerate(phase3["design"]["faults"]):
        project = fault["project"]
        base = base_configuration(project, fault["split"])
        changed = changed_configuration(project, base, fault["coordinates"])
        if fault["fault_type"] == "version_mismatch":
            changed = dict(base)
        reference = DirectNativeExecutor(graph_for(project), "fault-reference").execute(changed)
        if fault["fault_type"].startswith("stale_"):
            artifact = fault["fault_type"].split("_", 1)[1]
            candidate, reference, comparison, audit = stale_injection(project, artifact, base, changed)
            faults.append({**fault, "method": "stale_injection", "comparison": comparison,
                           "provenance_mismatches": audit["mismatch_count"],
                           "candidate_errors": candidate.artifacts["logical_failure"]["errors"],
                           "reference_errors": reference.artifacts["logical_failure"]["errors"]})
            continue
        methods = {}
        coordinates = set(fault["coordinates"])
        for method in ("declared", "dynamic", "static", "with_provenance", "full"):
            if fault["fault_type"] == "version_mismatch":
                graph = fault_graph(project, fault["producer"], set())
            else:
                graph = fault_graph(project, fault["producer"], coordinates if method == "declared" else set(),
                                    unresolved=method == "full")
            root = OUT / "rq-stores" / f"fault-{index}" / method
            if method == "dynamic":
                executor = DynamicDependencyTraceExecutor(graph, ArtifactStore(root), "fault-dynamic")
            else:
                executor = IncrementalEngine(graph, ArtifactStore(root), f"fault-{method}")
            executor.execute(base)
            if fault["fault_type"] == "version_mismatch":
                graph.producers[fault["producer"]].implementation += "-v2"
            candidate = executor.execute(changed)
            comparison = compare_runs(reference, candidate)
            audit = audit_provenance(candidate, required_reads(project))
            methods[method] = {
                "comparison": comparison, "provenance_mismatches": audit["mismatch_count"],
                "metrics": candidate.metrics, "nodes": candidate.nodes,
                "candidate_errors": candidate.artifacts["logical_failure"]["errors"],
                "reference_errors": reference.artifacts["logical_failure"]["errors"],
            }
        faults.append({**fault, "methods": methods})
    ablation = {}
    for method in ("declared", "dynamic", "static", "with_provenance", "full"):
        rows = [fault["methods"][method] for fault in faults if "methods" in fault]
        ablation[method] = {
            "runs": len(rows),
            "inconsistent_runs": sum(row["comparison"]["inconsistent_run"] for row in rows),
            "scientific_mismatches": sum(not row["comparison"]["artifact_equality"]["logical_failure"] for row in rows),
            "provenance_mismatches": sum(row["provenance_mismatches"] for row in rows),
            "wall_s": sum(row["metrics"]["total_wall_s"] for row in rows),
            "run_isolated_nodes": sum(row["metrics"]["run_isolated_nodes"] for row in rows),
        }
    report = {
        "metadata": {
            "script": "experiments/tcad/run_rq_experiments.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "phase3_sha256": hashlib.sha256((RESEARCH / "results/phase3/phase3-results.json").read_bytes()).hexdigest(),
        },
        "dependency_recovery": dependency,
        "faults": faults,
        "ablation": ablation,
        "stale_injection_provenance_detected": all(
            fault["provenance_mismatches"] > 0 for fault in faults if fault.get("method") == "stale_injection"),
    }
    (OUT / "rq-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dependency_recovery": dependency, "ablation": ablation,
                      "stale_injection_provenance_detected": report["stale_injection_provenance_detected"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
