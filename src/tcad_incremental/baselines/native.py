from __future__ import annotations

import copy
import time
from collections import defaultdict

from ..engine import RunResult
from ..evidence import DependencyGraph
from ..metrics import peak_rss_bytes
from ..serialization import canonical_bytes, sha256_bytes
from ..store import ArtifactStore

_STAGES = ("audit", "validation", "lookup", "execution", "storage")


def _stage_record():
    return {stage: {"wall_s": 0.0, "cpu_s": 0.0} for stage in _STAGES}


class DirectNativeExecutor:
    def __init__(self, graph: DependencyGraph, environment: str):
        self.graph = graph
        self.environment = environment

    def execute(self, configuration: dict) -> RunResult:
        configuration = copy.deepcopy(configuration)
        artifacts = {}
        nodes = {}
        stages = _stage_record()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        for name in self.graph.topological_order:
            producer = self.graph.producers[name]
            inputs = {predecessor: artifacts[predecessor] for predecessor in producer.predecessors}
            execution_wall = time.perf_counter()
            execution_cpu = time.process_time()
            value = producer.produce(configuration, inputs)
            stages["execution"]["wall_s"] += time.perf_counter() - execution_wall
            stages["execution"]["cpu_s"] += time.process_time() - execution_cpu
            validation_wall = time.perf_counter()
            validation_cpu = time.process_time()
            valid = bool(producer.contract(value))
            stages["validation"]["wall_s"] += time.perf_counter() - validation_wall
            stages["validation"]["cpu_s"] += time.process_time() - validation_cpu
            if not valid:
                raise ValueError(f"Producer contract violated: {name}")
            artifacts[name] = value
            nodes[name] = {
                "status": "built", "reason": "direct_native",
                "artifact_id": "", "cache_key": "", "storage_scope": "none",
            }
        total_wall = time.perf_counter() - wall_start
        total_cpu = time.process_time() - cpu_start
        return RunResult(
            "direct_native", self.environment, configuration, artifacts, {}, nodes,
            {
                "total_wall_s": total_wall, "total_cpu_s": total_cpu, "stages": stages,
                "other_wall_s": max(0.0, total_wall - sum(v["wall_s"] for v in stages.values())),
                "other_cpu_s": max(0.0, total_cpu - sum(v["cpu_s"] for v in stages.values())),
                "peak_rss_bytes": peak_rss_bytes(), "nodes": len(nodes),
                "reused_nodes": 0, "built_nodes": len(nodes), "forced_rebuild_nodes": 0,
                "run_isolated_nodes": 0, "unrepresented_nodes": 0,
                "dynamic_conservative_nodes": 0, "run_id": None,
                "reuse_coverage": 0.0, "cold_start": True, "cache_entries_before": 0,
                "store": {"hits": 0, "misses": 0, "bytes_read": 0, "bytes_written": 0,
                          "footprint_bytes": 0},
            })


class WholeConfigurationCacheExecutor:
    def __init__(self, graph: DependencyGraph, store: ArtifactStore, environment: str):
        self.graph = graph
        self.store = store
        self.environment = environment
        self.graph_implementation = {
            name: producer.implementation for name, producer in graph.producers.items()}

    def _key(self, configuration: dict, name: str) -> str:
        return sha256_bytes(canonical_bytes({
            "whole_configuration_version": 1,
            "environment": self.environment,
            "graph_implementation": self.graph_implementation,
            "configuration": configuration,
            "node": name,
        }))

    def execute(self, configuration: dict) -> RunResult:
        configuration = copy.deepcopy(configuration)
        self.store.reset_counters()
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        stages = _stage_record()
        keys = {name: self._key(configuration, name) for name in self.graph.topological_order}
        cached = {}
        for name, key in keys.items():
            lookup_wall = time.perf_counter()
            stored = self.store.load(key)
            stages["lookup"]["wall_s"] += time.perf_counter() - lookup_wall
            if stored is not None and self.graph.producers[name].contract(stored.value):
                cached[name] = stored
        warm = len(cached) == len(keys)
        artifacts = {}
        provenance = {}
        nodes = {}
        if warm:
            for name in self.graph.topological_order:
                stored = cached[name]
                stored.provenance["artifact_id"] = stored.artifact_id
                artifacts[name] = stored.value
                provenance[name] = stored.provenance
                nodes[name] = {
                    "status": "reused", "reason": "whole_configuration_hit",
                    "artifact_id": stored.artifact_id, "cache_key": keys[name],
                    "storage_scope": "shared_cache", "run_id": None,
                }
        else:
            for name in self.graph.topological_order:
                producer = self.graph.producers[name]
                inputs = {predecessor: artifacts[predecessor] for predecessor in producer.predecessors}
                execution_wall = time.perf_counter()
                execution_cpu = time.process_time()
                value = producer.produce(configuration, inputs)
                stages["execution"]["wall_s"] += time.perf_counter() - execution_wall
                stages["execution"]["cpu_s"] += time.process_time() - execution_cpu
                if not producer.contract(value):
                    raise ValueError(f"Producer contract violated: {name}")
                artifact_provenance = {
                    "configuration": copy.deepcopy(configuration),
                    "artifact_id": "", "storage_scope": "shared_cache",
                    "producer": name, "environment": self.environment,
                    "graph_implementation": self.graph_implementation,
                }
                storage_wall = time.perf_counter()
                stored = self.store.put(keys[name], value, artifact_provenance)
                stages["storage"]["wall_s"] += time.perf_counter() - storage_wall
                stored.provenance["artifact_id"] = stored.artifact_id
                artifacts[name] = stored.value
                provenance[name] = stored.provenance
                nodes[name] = {
                    "status": "built", "reason": "whole_configuration_miss",
                    "artifact_id": stored.artifact_id, "cache_key": keys[name],
                    "storage_scope": "shared_cache", "run_id": None,
                }
        total_wall = time.perf_counter() - wall_start
        total_cpu = time.process_time() - cpu_start
        reused = len(keys) if warm else 0
        return RunResult(
            "whole_configuration", self.environment, configuration, artifacts, provenance, nodes,
            {
                "total_wall_s": total_wall, "total_cpu_s": total_cpu, "stages": stages,
                "other_wall_s": max(0.0, total_wall - sum(v["wall_s"] for v in stages.values())),
                "other_cpu_s": max(0.0, total_cpu - sum(v["cpu_s"] for v in stages.values())),
                "peak_rss_bytes": peak_rss_bytes(), "nodes": len(nodes),
                "reused_nodes": reused, "built_nodes": len(nodes) - reused,
                "forced_rebuild_nodes": 0, "run_isolated_nodes": 0,
                "unrepresented_nodes": 0, "dynamic_conservative_nodes": 0,
                "run_id": None, "reuse_coverage": reused / len(nodes),
                "cold_start": self.store.hits == 0,
                "cache_entries_before": self.store.hits + self.store.misses,
                "store": self.store.counters(),
            })
