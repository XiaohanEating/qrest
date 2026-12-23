from __future__ import annotations

import copy
import functools
import time
from collections import defaultdict
from pathlib import Path

import joblib

from ..engine import RunResult
from ..evidence import DependencyGraph
from ..metrics import peak_rss_bytes
from .native import _stage_record


class JoblibMemoryExecutor:
    def __init__(self, graph: DependencyGraph, root: str | Path, environment: str):
        self.graph = graph
        self.environment = environment
        self.root = Path(root)
        self.memory = joblib.Memory(self.root / "joblib", verbose=0)
        self.calls = defaultdict(int)
        self.cached = {
            name: self._cached_producer(name, producer)
            for name, producer in graph.producers.items()
        }

    def _cached_producer(self, name: str, producer):
        @functools.wraps(producer.produce)
        def invoke(configuration, inputs):
            self.calls[name] += 1
            return producer.produce(configuration, inputs)

        return self.memory.cache(invoke)

    def execute(self, configuration: dict) -> RunResult:
        configuration = copy.deepcopy(configuration)
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        stages = _stage_record()
        artifacts = {}
        nodes = {}
        for name in self.graph.topological_order:
            producer = self.graph.producers[name]
            projection = {coordinate: configuration[coordinate] for coordinate in producer.reads}
            projection["__tcad_environment__"] = self.environment
            projection["__tcad_implementation__"] = producer.implementation
            inputs = {predecessor: artifacts[predecessor] for predecessor in producer.predecessors}
            before = self.calls[name]
            execution_wall = time.perf_counter()
            execution_cpu = time.process_time()
            value = self.cached[name](projection, inputs)
            stages["execution"]["wall_s"] += time.perf_counter() - execution_wall
            stages["execution"]["cpu_s"] += time.process_time() - execution_cpu
            if not producer.contract(value):
                raise ValueError(f"Producer contract violated: {name}")
            artifacts[name] = value
            hit = self.calls[name] == before
            nodes[name] = {
                "status": "reused" if hit else "built",
                "reason": "joblib_hit" if hit else "joblib_miss",
                "artifact_id": "", "cache_key": "", "storage_scope": "joblib",
            }
        total_wall = time.perf_counter() - wall_start
        total_cpu = time.process_time() - cpu_start
        reused = sum(node["status"] == "reused" for node in nodes.values())
        footprint = sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())
        return RunResult(
            "joblib_memory", self.environment, configuration, artifacts, {}, nodes,
            {
                "total_wall_s": total_wall, "total_cpu_s": total_cpu, "stages": stages,
                "other_wall_s": max(0.0, total_wall - sum(v["wall_s"] for v in stages.values())),
                "other_cpu_s": max(0.0, total_cpu - sum(v["cpu_s"] for v in stages.values())),
                "peak_rss_bytes": peak_rss_bytes(), "nodes": len(nodes),
                "reused_nodes": reused, "built_nodes": len(nodes) - reused,
                "forced_rebuild_nodes": 0, "run_isolated_nodes": 0,
                "unrepresented_nodes": 0, "dynamic_conservative_nodes": 0,
                "run_id": None, "reuse_coverage": reused / len(nodes),
                "cold_start": reused == 0, "cache_entries_before": 0,
                "producer_calls": dict(self.calls),
                "store": {"hits": reused, "misses": len(nodes) - reused,
                          "bytes_read": 0, "bytes_written": 0, "footprint_bytes": footprint},
            })
