from __future__ import annotations

import copy
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .evidence import DependencyGraph
from .errors import ArtifactRepresentationError
from .metrics import peak_rss_bytes
from .serialization import artifact_digest, artifact_equal, canonical_bytes, sha256_bytes
from .store import ArtifactStore, StoredArtifact

_STAGES = ("audit", "validation", "lookup", "execution", "storage")
_CACHE_KEY_VERSION = 3


@dataclass
class RunResult:
    mode: str
    environment: str
    configuration: dict
    artifacts: dict[str, object]
    provenance: dict[str, dict]
    nodes: dict[str, dict]
    metrics: dict

    def to_record(self) -> dict:
        return {
            "mode": self.mode,
            "environment": self.environment,
            "configuration": self.configuration,
            "nodes": self.nodes,
            "provenance": self.provenance,
            "metrics": self.metrics,
        }


class IncrementalEngine:
    def __init__(self, graph: DependencyGraph, store: ArtifactStore, environment: str):
        self.graph = graph
        self.store = store
        self.environment = environment

    def execute(self, configuration: dict, reuse: bool = True,
                force_nodes: set[str] | None = None) -> RunResult:
        unknown_forced = (force_nodes or set()) - self.graph.producers.keys()
        if unknown_forced:
            raise ValueError(f"Unknown forced nodes: {sorted(unknown_forced)}")
        configuration = copy.deepcopy(configuration)
        entries_before = self.store.entry_count()
        self.store.reset_counters()
        costs = {stage: defaultdict(float) for stage in _STAGES}
        total_wall_start = time.perf_counter()
        total_cpu_start = time.process_time()

        def timed(stage: str, function, bucket: dict | None = None):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            try:
                return function()
            finally:
                wall = time.perf_counter() - wall_start
                cpu = time.process_time() - cpu_start
                costs[stage]["wall_s"] += wall
                costs[stage]["cpu_s"] += cpu
                if bucket is not None:
                    bucket[stage]["wall_s"] += wall
                    bucket[stage]["cpu_s"] += cpu

        conservative = timed("audit", lambda: self.graph.conservative_closure)
        forced_closure = self.graph.descendants(force_nodes or set())
        run_id = uuid.uuid4().hex if reuse and (conservative or forced_closure) else None
        artifacts: dict[str, object] = {}
        provenance: dict[str, dict] = {}
        node_records: dict[str, dict] = {}
        dynamic_conservative: set[str] = set()

        for name in self.graph.topological_order:
            producer = self.graph.producers[name]
            if any(predecessor in dynamic_conservative for predecessor in producer.predecessors):
                dynamic_conservative.add(name)
            timing = {stage: defaultdict(float) for stage in _STAGES}
            inputs = {predecessor: artifacts[predecessor] for predecessor in producer.predecessors}
            predecessor_ids = {predecessor: provenance[predecessor]["artifact_id"]
                               for predecessor in producer.predecessors}
            coordinate_values = {coordinate: configuration[coordinate] for coordinate in producer.reads}
            key_material = {
                "cache_key_version": _CACHE_KEY_VERSION,
                "producer": name,
                "implementation": producer.implementation,
                "environment": self.environment,
                "coordinates": coordinate_values,
                "predecessors": predecessor_ids,
                "evidence": producer.evidence_record(),
                "stochastic": producer.stochastic,
            }
            cache_key = timed(
                "lookup", lambda material=key_material: sha256_bytes(canonical_bytes(material)), timing)
            full_provenance = {
                **key_material,
                "artifact_id": "",
                "configuration": copy.deepcopy(configuration),
                "randomness": "stochastic" if producer.stochastic else "deterministic",
            }
            must_force = name in conservative or name in forced_closure or name in dynamic_conservative
            run_isolated = reuse and (name in conservative or name in dynamic_conservative
                                      or name in forced_closure)
            representation_error = None
            stored = None
            reason = ""
            if reuse and not must_force:
                stored = timed("storage", lambda key=cache_key: self.store.load(key), timing)
                if stored is not None:
                    contract_valid = timed(
                        "validation", lambda value=stored.value: bool(producer.contract(value)), timing)
                    if contract_valid:
                        reason = "valid_cache_key"
                    else:
                        reason = "cached_contract_violation"
                        stored = None
            if stored is None:
                if not reuse:
                    reason = "full_rerun"
                elif name in conservative:
                    reason = "unresolved_or_conflicting_dependency"
                elif name in dynamic_conservative:
                    reason = "unrepresented_upstream"
                elif name in forced_closure:
                    reason = "explicit_forced_closure"
                elif not reason:
                    reason = "cache_miss"
                value = timed("execution", lambda: producer.produce(configuration, inputs), timing)
                contract_valid = timed(
                    "validation", lambda: bool(producer.contract(value)), timing)
                if not contract_valid:
                    raise ValueError(f"Producer contract violated: {name}")
                try:
                    full_provenance["artifact_id"] = artifact_digest(value)
                    full_provenance["identity_scope"] = "content"
                    full_provenance["storage_scope"] = (
                        "run_isolated" if run_isolated else "shared_cache" if reuse else "full_rerun_store")
                    stored = timed(
                        "storage",
                        lambda: self.store.put(
                            cache_key, value, full_provenance, run_id if run_isolated else None),
                        timing)
                except ArtifactRepresentationError as exc:
                    if run_id is None:
                        run_id = uuid.uuid4().hex
                    representation_error = str(exc)
                    reason = "unrepresented_artifact" if reuse else "full_rerun"
                    dynamic_conservative.add(name)
                    artifact_id = sha256_bytes(
                        f"run-local-unrepresented:{run_id}:{name}".encode("utf-8"))
                    full_provenance.update({
                        "artifact_id": artifact_id,
                        "identity_scope": "run_local_unrepresented",
                        "storage_scope": "run_memory_unrepresented",
                        "representation_error": representation_error,
                    })
                    stored = StoredArtifact(value, artifact_id, full_provenance)
                    must_force = True
                    run_isolated = False
            status = "reused" if reason == "valid_cache_key" else (
                "forced-rebuild" if must_force and reuse else "built")
            stored.provenance["artifact_id"] = stored.artifact_id
            artifacts[name] = stored.value
            provenance[name] = stored.provenance
            storage_scope = stored.provenance.get(
                "storage_scope", "shared_cache" if reuse else "full_rerun_store")
            node_records[name] = {
                "status": status,
                "reason": reason,
                "cache_key": cache_key,
                "artifact_id": stored.artifact_id,
                "stochastic": producer.stochastic,
                "storage_scope": storage_scope,
                "run_id": run_id if storage_scope in {"run_isolated", "run_memory_unrepresented"} else None,
                "representation_error": representation_error,
                "times": {stage: dict(values) for stage, values in timing.items() if values},
            }

        total_wall = time.perf_counter() - total_wall_start
        total_cpu = time.process_time() - total_cpu_start
        stage_records = {
            stage: {"wall_s": values["wall_s"], "cpu_s": values["cpu_s"]}
            for stage, values in costs.items()
        }
        reused = sum(record["status"] == "reused" for record in node_records.values())
        forced = sum(record["status"] == "forced-rebuild" for record in node_records.values())
        built = sum(record["status"] == "built" for record in node_records.values())
        metrics = {
            "total_wall_s": total_wall,
            "total_cpu_s": total_cpu,
            "stages": stage_records,
            "other_wall_s": max(0.0, total_wall - sum(values["wall_s"] for values in stage_records.values())),
            "other_cpu_s": max(0.0, total_cpu - sum(values["cpu_s"] for values in stage_records.values())),
            "peak_rss_bytes": peak_rss_bytes(),
            "nodes": len(node_records),
            "reused_nodes": reused,
            "built_nodes": built,
            "forced_rebuild_nodes": forced,
            "run_isolated_nodes": sum(
                record["storage_scope"] == "run_isolated" for record in node_records.values()),
            "unrepresented_nodes": sum(
                record["storage_scope"] == "run_memory_unrepresented" for record in node_records.values()),
            "dynamic_conservative_nodes": len(dynamic_conservative),
            "run_id": run_id,
            "reuse_coverage": reused / len(node_records) if node_records else 0.0,
            "cold_start": entries_before == 0,
            "cache_entries_before": entries_before,
            "store": self.store.counters(),
        }
        return RunResult(
            "incremental" if reuse else "full_rerun", self.environment, configuration,
            artifacts, provenance, node_records, metrics)


def full_rerun(graph: DependencyGraph, configuration: dict, store_root: str | Path,
               environment: str) -> RunResult:
    store = ArtifactStore(store_root)
    if store.entry_count():
        raise ValueError("Independent Full Rerun requires an empty artifact store")
    return IncrementalEngine(graph, store, environment).execute(configuration, reuse=False)


def compare_runs(reference: RunResult, candidate: RunResult) -> dict:
    names = list(reference.artifacts)
    missing = sorted(set(names) ^ set(candidate.artifacts))
    comparisons = {
        name: artifact_equal(reference.artifacts[name], candidate.artifacts[name])
        for name in names if name in candidate.artifacts
    }
    mismatches = sorted(name for name, equal in comparisons.items() if not equal)
    return {
        "compared_nodes": len(comparisons),
        "equal_nodes": sum(comparisons.values()),
        "artifact_equality": comparisons,
        "missing_or_extra_nodes": missing,
        "inconsistent_nodes": mismatches,
        "inconsistent_run": bool(mismatches or missing),
    }


def audit_provenance(result: RunResult, required_reads: dict[str, tuple[str, ...]]) -> dict:
    mismatches = []
    consumption = []
    for name, provenance in result.provenance.items():
        created = provenance["configuration"]
        for coordinate in required_reads.get(name, ()):
            if created.get(coordinate) != result.configuration.get(coordinate):
                mismatches.append({
                    "node": name,
                    "coordinate": coordinate,
                    "created_value": created.get(coordinate),
                    "required_value": result.configuration.get(coordinate),
                    "status": result.nodes[name]["status"],
                })
        for predecessor, artifact_id in provenance["predecessors"].items():
            consumption.append({
                "consumer": name,
                "predecessor": predecessor,
                "artifact_id": artifact_id,
                "producer_configuration": result.provenance[predecessor]["configuration"],
                "consumer_configuration": result.configuration,
            })
    return {
        "required_reads": {name: list(coordinates) for name, coordinates in required_reads.items()},
        "mismatches": mismatches,
        "mismatch_count": len(mismatches),
        "consumption": consumption,
    }
