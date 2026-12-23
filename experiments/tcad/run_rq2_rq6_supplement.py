from __future__ import annotations

import hashlib
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental import ArtifactStore, IncrementalEngine, UnresolvedAccess, audit_provenance, compare_runs
from tcad_incremental.baselines import DirectNativeExecutor
from tcad_incremental.baselines.dynamic import AccessTrackingDict
from tcad_incremental.evidence import DependencyEvidence, DependencyGraph, EvidenceState
from tcad_incremental.recovery import audit_graph
from tcad_incremental.serialization import artifact_digest, artifact_equal
from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION, make_quits_memory_graph
from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION, build_circuit as stim_build_circuit, make_stim_memory_graph

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/rq2-rq6-supplement"


def graph_hash(graph):
    return hashlib.sha256(json.dumps({
        name: {"reads": producer.reads, "predecessors": producer.predecessors,
               "unresolved": [item.reason for item in producer.unresolved_accesses]}
        for name, producer in graph.producers.items()}, sort_keys=True).encode()).hexdigest()


def dynamic_circuit(configuration, inputs):
    selected = configuration[configuration["noise_key"]]
    effective = dict(configuration, physical_error_rate=selected)
    return stim_build_circuit(effective, inputs)


def incomplete_graph(project, organization="explicit"):
    graph = make_stim_memory_graph() if project == "Stim" else make_quits_memory_graph()
    producers = []
    for producer in graph.producers.values():
        if project == "Stim" and producer.name == "circuit" and organization == "dynamic":
            producer = replace(producer, produce=dynamic_circuit,
                               reads=("distance", "rounds", "noise_key"),
                               implementation="stim-dynamic-circuit-v1")
        if producer.name == "circuit":
            producer = replace(producer, reads=tuple(
                name for name in producer.reads if name not in {"physical_error_rate", "noise"}))
        if producer.name == "dem":
            producer = replace(producer, reads=tuple(
                name for name in producer.reads if name != "decompose_errors"))
        producers.append(producer)
    return DependencyGraph(producers)


def complete_truth_graph(project, organization="explicit"):
    graph = incomplete_graph(project, organization)
    producers = []
    for producer in graph.producers.values():
        if producer.name == "circuit":
            if project == "Stim":
                reads = set(producer.reads) | ({"physical_error_rate", "alternate_error_rate"}
                                               if organization == "dynamic" else {"physical_error_rate"})
            else:
                reads = set(producer.reads) | {"noise"}
            producer = replace(producer, reads=tuple(sorted(reads)))
        elif producer.name == "dem":
            producer = replace(producer, reads=("decompose_errors",))
        producers.append(producer)
    return DependencyGraph(producers)


def configuration_for(case):
    project = case["project"]
    if project == "Stim":
        base = dict(DEFAULT_CONFIGURATION, shots=16, decompose_errors=True)
        if case["organization"] == "dynamic":
            base.update(noise_key="physical_error_rate", alternate_error_rate=0.01)
    else:
        base = dict(DEFAULT_QUITS_CONFIGURATION, code=case["code"], decoder="BP-OSD",
                    decompose_errors=False, shots=8)
    changed = dict(base)
    if case["change"] == "noise":
        if project == "Stim":
            changed["physical_error_rate"] = 0.02
        else:
            changed["noise"] = "SI1000"
    elif case["change"] == "dem":
        changed["decompose_errors"] = not base["decompose_errors"]
    elif case["change"] == "dynamic_primary":
        changed["physical_error_rate"] = 0.02
    elif case["change"] == "dynamic_alternate":
        base.update(noise_key="alternate_error_rate", alternate_error_rate=0.01)
        changed = dict(base, alternate_error_rate=0.05)
    return base, changed


def variant_configuration(case, coordinate):
    base = case["base"]
    variant = dict(base)
    if coordinate not in base:
        return None
    if coordinate == "distance":
        variant[coordinate] = 5 if base[coordinate] == 3 else 3
    elif coordinate in {"rounds"}:
        variant[coordinate] = base[coordinate] + 1
    elif coordinate in {"physical_error_rate", "alternate_error_rate"}:
        variant[coordinate] = base[coordinate] * 2
    elif coordinate == "decompose_errors":
        variant[coordinate] = not base[coordinate]
    elif coordinate == "shots":
        variant[coordinate] = base[coordinate] * 2
    elif coordinate in {"sampler_seed", "decoder_seed"}:
        variant[coordinate] = base[coordinate] + 1
    elif coordinate == "code":
        variant[coordinate] = {"BB": "HGP", "HGP": "QLP", "QLP": "HGP"}[base[coordinate]]
    elif coordinate == "extractor":
        variant[coordinate] = "custom" if base[coordinate] == "zxcoloration" and base["code"] == "BB" else "cardinal" if base[coordinate] == "zxcoloration" else "zxcoloration"
    elif coordinate == "noise":
        variant[coordinate] = "SI1000" if base[coordinate] == "SD6" else "SD6"
    elif coordinate == "decoder":
        variant[coordinate] = "PyMatching" if base[coordinate] == "BP-OSD" else "BP-OSD"
    elif coordinate == "noise_key":
        variant[coordinate] = "alternate_error_rate" if base[coordinate] == "physical_error_rate" else "physical_error_rate"
    else:
        return None
    return variant


def direct_probes(case, development=True):
    graph = incomplete_graph(case["project"], case["organization"])
    direct = DirectNativeExecutor(graph, "probe").execute(case["base"])
    probes = []
    reserved = {"alternate_error_rate", "noise_key"} if development else set()
    for name in graph.topological_order:
        producer = graph.producers[name]
        base_inputs = {p: direct.artifacts[p] for p in producer.predecessors}
        base_output = direct.artifacts[name]
        for coordinate in sorted(case["base"]):
            if coordinate in reserved:
                continue
            variant = variant_configuration(case, coordinate)
            if variant is None or variant == case["base"]:
                continue
            try:
                output = producer.produce(variant, base_inputs)
                changed = not artifact_equal(output, base_output)
                probes.append({"producer": name, "coordinate": coordinate, "status": "executed",
                               "changed": changed, "base_digest": artifact_digest(base_output),
                               "variant_digest": artifact_digest(output)})
            except Exception as exc:
                probes.append({"producer": name, "coordinate": coordinate, "status": "execution_failure",
                               "error": f"{type(exc).__name__}: {exc}"})
    return probes


def finite_recovery(case, probes):
    incomplete = incomplete_graph(case["project"], case["organization"])
    evidence = DependencyEvidence(EvidenceState.EXECUTION_OBSERVED, "Development direct-producer perturbation")
    predicted = {}
    unprobed = {}
    producers = []
    for name, original in incomplete.producers.items():
        recovered = set(original.reads)
        for probe in probes:
            if probe["producer"] == name and probe["status"] == "executed" and probe["changed"]:
                recovered.add(probe["coordinate"])
        attempted = {probe["coordinate"] for probe in probes if probe["producer"] == name}
        unprobed[name] = set(case["base"]) - attempted
        predicted[name] = recovered
        producers.append(replace(original, reads=tuple(sorted(recovered)),
                                 coordinate_evidence={**original.coordinate_evidence,
                                                      **{coordinate: evidence for coordinate in recovered}}))
    return DependencyGraph(producers), predicted, unprobed


def dynamic_recovery(case):
    graph = incomplete_graph(case["project"], case["organization"])
    artifacts = {}
    predicted = {}
    for name in graph.topological_order:
        producer = graph.producers[name]
        configuration = AccessTrackingDict(case["base"])
        inputs = AccessTrackingDict({p: artifacts[p] for p in producer.predecessors})
        artifacts[name] = producer.produce(configuration, inputs)
        predicted[name] = set(configuration.accesses)
    return predicted


def enriched_configuration(graph, configuration):
    result = dict(configuration)
    for producer in graph.producers.values():
        function = producer.produce
        from tcad_incremental.baselines.dynamic import _global_reads
        for name in _global_reads(function):
            result[f"__tcad_global__{name}"] = function.__globals__[name]
    return result


def merge_graphs(static_graph, finite_graph):
    if static_graph is None:
        return finite_graph
    if finite_graph is None:
        return static_graph
    producers = []
    for name in static_graph.producers:
        left = static_graph.producers[name]
        right = finite_graph.producers[name]
        producers.append(replace(left, reads=tuple(sorted(set(left.reads) | set(right.reads))),
                                 predecessors=tuple(sorted(set(left.predecessors) | set(right.predecessors)))))
    return DependencyGraph(producers)


def execution_graph(case, static, finite, conservative, static_audit, finite_graph, finite_unprobed):
    graph = merge_graphs(static_audit.graph if static else None, finite_graph if finite else None)
    if graph is None:
        graph = incomplete_graph(case["project"], case["organization"])
    producers = []
    for name, producer in graph.producers.items():
        unresolved = ()
        if conservative:
            residual = set()
            if static:
                residual.update(item.reason for item in static_audit.unresolved[name])
            if finite and finite_unprobed[name]:
                residual.add("unprobed configuration coordinates")
            if not static and not finite and name in {"circuit", "dem"}:
                residual.add("incomplete declaration without recovery evidence")
            unresolved = tuple(UnresolvedAccess(f"ablation:{name}", reason) for reason in sorted(residual))
        producers.append(replace(producer, unresolved_accesses=unresolved))
    return DependencyGraph(producers)


def required_reads(graph):
    result = {}
    for name in graph.topological_order:
        producer = graph.producers[name]
        coordinates = set(producer.reads)
        for predecessor in producer.predecessors:
            coordinates.update(result[predecessor])
        result[name] = tuple(sorted(coordinates))
    return result


def recovery_metrics(predicted, truth):
    tp = len(predicted & truth); fp = len(predicted - truth); fn = len(truth - predicted)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "fnr": fn / (tp + fn) if tp + fn else None}


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    phase3 = json.loads((RESEARCH / "results/phase3/phase3-results.json").read_text(encoding="utf-8"))
    g1_path = RESEARCH / "results/phase3/phase3-results.json"
    g1_frozen_hash = hashlib.sha256(g1_path.read_bytes()).hexdigest()
    cases = [
        {"name": "stim-explicit-noise", "project": "Stim", "organization": "explicit", "change": "noise"},
        {"name": "stim-explicit-dem", "project": "Stim", "organization": "explicit", "change": "dem"},
        {"name": "stim-dynamic-primary", "project": "Stim", "organization": "dynamic", "change": "dynamic_primary"},
        {"name": "stim-dynamic-alternate", "project": "Stim", "organization": "dynamic", "change": "dynamic_alternate"},
        {"name": "quits-bb-noise", "project": "Quits", "organization": "explicit", "code": "BB", "change": "noise"},
        {"name": "quits-hgp-dem", "project": "Quits", "organization": "explicit", "code": "HGP", "change": "dem"},
        {"name": "quits-qlp-noise", "project": "Quits", "organization": "explicit", "code": "QLP", "change": "noise"},
        {"name": "quits-qlp-dem", "project": "Quits", "organization": "explicit", "code": "QLP", "change": "dem"},
    ]
    common_hashes = set()
    recovery_rows = []
    execution_rows = []
    probe_records = {}
    for case in cases:
        case["base"], case["changed"] = configuration_for(case)
        incomplete = incomplete_graph(case["project"], case["organization"])
        common_hashes.add(graph_hash(incomplete))
        probes = direct_probes(case, development=True)
        probe_records[case["name"]] = probes
        finite_graph, finite_predicted, finite_unprobed = finite_recovery(case, probes)
        static_audit = audit_graph(incomplete)
        dynamic_predicted = dynamic_recovery(case)
        hybrid_predicted = {name: set(static_audit.predicted_reads[name]) | set(finite_predicted[name])
                            for name in finite_predicted}
        declared_predicted = {name: set(producer.reads) for name, producer in incomplete.producers.items()}
        truth_graph = complete_truth_graph(case["project"], case["organization"])
        truth = {(name, coordinate) for name, producer in truth_graph.producers.items()
                 for coordinate in producer.reads if not coordinate.startswith("__tcad_global__")}
        methods = {"declared": declared_predicted, "static": static_audit.predicted_reads,
                   "finite": finite_predicted, "dynamic": dynamic_predicted,
                   "hybrid": hybrid_predicted}
        for method, predictions in methods.items():
            predicted = {(name, coordinate) for name, coordinates in predictions.items()
                         for coordinate in coordinates if not coordinate.startswith("__tcad_global__")}
            recovery_rows.append({"case": case["name"], "method": method,
                                  **recovery_metrics(predicted, truth),
                                  "predicted_reads": sorted(predicted), "truth_reads": sorted(truth)})
        reference = DirectNativeExecutor(truth_graph, "supplement-reference").execute(case["changed"])
        if case["change"] == "dem":
            if reference.artifacts["dem"] == DirectNativeExecutor(truth_graph, "base-dem").execute(case["base"]).artifacts["dem"]:
                raise AssertionError(f"Unchanged DEM fault: {case['name']}")
        for static, finite, provenance, conservative in itertools.product((False, True), repeat=4):
            graph = execution_graph(case, static, finite, conservative, static_audit,
                                    finite_graph, finite_unprobed)
            store = ArtifactStore(OUT / "stores" / case["name"] /
                                  f"s{int(static)}f{int(finite)}p{int(provenance)}c{int(conservative)}")
            engine = IncrementalEngine(graph, store, "rq2-rq6-supplement")
            engine.execute(enriched_configuration(graph, case["base"]))
            candidate = engine.execute(enriched_configuration(graph, case["changed"]))
            comparison = compare_runs(reference, candidate)
            audit = audit_provenance(candidate, required_reads(truth_graph)) if provenance else {"mismatch_count": 0}
            execution_rows.append({
                "case": case["name"], "static": static, "finite": finite,
                "provenance": provenance, "conservative": conservative,
                "graph_hash": graph_hash(graph), "comparison": comparison,
                "provenance_mismatches": audit["mismatch_count"],
                "rebuilt_nodes": sum(node["status"] != "reused" for node in candidate.nodes.values()),
                "run_isolated_nodes": candidate.metrics["run_isolated_nodes"],
                "wall_s": candidate.metrics["total_wall_s"],
                "candidate_errors": candidate.artifacts["logical_failure"]["errors"],
                "reference_errors": reference.artifacts["logical_failure"]["errors"],
            })
    variants = {}
    for static, finite, provenance, conservative in itertools.product((False, True), repeat=4):
        name = f"s{int(static)}f{int(finite)}p{int(provenance)}c{int(conservative)}"
        rows = [row for row in execution_rows if (row["static"], row["finite"], row["provenance"], row["conservative"])
                == (static, finite, provenance, conservative)]
        variants[name] = {
            "runs": len(rows), "inconsistent_runs": sum(row["comparison"]["inconsistent_run"] for row in rows),
            "scientific_mismatches": sum(not row["comparison"]["artifact_equality"]["logical_failure"] for row in rows),
            "provenance_mismatches": sum(row["provenance_mismatches"] for row in rows),
            "rebuilt_nodes": sum(row["rebuilt_nodes"] for row in rows),
            "run_isolated_nodes": sum(row["run_isolated_nodes"] for row in rows),
            "wall_s": sum(row["wall_s"] for row in rows),
        }
    module_effects = {}
    for module in ("static", "finite", "provenance", "conservative"):
        other = [name for name in ("static", "finite", "provenance", "conservative") if name != module]
        pairs = []
        for row in execution_rows:
            if row[module]:
                counterpart = next(item for item in execution_rows if item["case"] == row["case"]
                                   and item[module] is False and all(item[name] == row[name] for name in other))
                pairs.append({"off": counterpart, "on": row})
        module_effects[module] = {
            "paired_cases": len(pairs),
            "inconsistent_delta": sum(pair["on"]["comparison"]["inconsistent_run"]
                                       - pair["off"]["comparison"]["inconsistent_run"] for pair in pairs),
            "scientific_delta": sum((not pair["on"]["comparison"]["artifact_equality"]["logical_failure"])
                                     - (not pair["off"]["comparison"]["artifact_equality"]["logical_failure"]) for pair in pairs),
            "provenance_detection_delta": sum(pair["on"]["provenance_mismatches"]
                                               - pair["off"]["provenance_mismatches"] for pair in pairs),
            "rebuilt_nodes_delta": sum(pair["on"]["rebuilt_nodes"] - pair["off"]["rebuilt_nodes"] for pair in pairs),
        }
    report = {
        "metadata": {"protocol": "rq2-rq6-supplement-protocol.md", "g1_frozen_hash": g1_frozen_hash,
                     "common_incomplete_hashes": sorted(common_hashes), "ast_recovery_implemented": True,
                     "development_probe_reserved_coordinates": ["alternate_error_rate", "noise_key"]},
        "rq2_recovery": recovery_rows, "probes": probe_records,
        "rq6_variants": variants, "module_effects": module_effects, "execution": execution_rows,
    }
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rq2": recovery_rows, "rq6_variants": variants,
                      "module_effects": module_effects}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
