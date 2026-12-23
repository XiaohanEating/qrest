from __future__ import annotations

import copy
import dis
import time
import types

from ..engine import IncrementalEngine, RunResult
from ..evidence import DependencyEvidence, DependencyGraph, EvidenceState, Producer
from ..store import ArtifactStore


class AccessTrackingDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accesses = set()

    def __getitem__(self, key):
        self.accesses.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accesses.add(key)
        return super().get(key, default)


def _global_reads(function) -> set[str]:
    globals_dict = getattr(function, "__globals__", {})
    reads = set()
    for instruction in dis.get_instructions(function):
        if instruction.opname != "LOAD_GLOBAL":
            continue
        name = instruction.argval
        value = globals_dict.get(name)
        if isinstance(value, types.ModuleType) or callable(value) or value is None:
            continue
        if isinstance(value, (str, int, float, bool, bytes, dict, list, tuple)):
            reads.add(name)
    return reads


class DynamicDependencyTraceExecutor:
    def __init__(self, graph: DependencyGraph, store: ArtifactStore, environment: str):
        self.original_graph = graph
        self.store = store
        self.environment = environment + ";dynamic-trace-v1"
        self.reads = {name: set() for name in graph.producers}
        self.predecessors = {name: set() for name in graph.producers}
        self.global_names = {name: set() for name in graph.producers}
        self.last_trace = {}

    @staticmethod
    def _global_key(name: str) -> str:
        return f"__tcad_global__{name}"

    def _trace(self, configuration: dict) -> tuple[float, float]:
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        artifacts = {}
        trace = {}
        for name in self.original_graph.topological_order:
            producer = self.original_graph.producers[name]
            tracked_configuration = AccessTrackingDict(configuration)
            tracked_inputs = AccessTrackingDict({
                predecessor: artifacts[predecessor] for predecessor in producer.predecessors})
            value = producer.produce(tracked_configuration, tracked_inputs)
            if not producer.contract(value):
                raise ValueError(f"Producer contract violated during trace: {name}")
            artifacts[name] = value
            global_names = _global_reads(producer.produce)
            self.reads[name].update(tracked_configuration.accesses)
            self.predecessors[name].update(tracked_inputs.accesses)
            self.global_names[name].update(global_names)
            trace[name] = {
                "configuration_reads": sorted(tracked_configuration.accesses),
                "predecessor_reads": sorted(tracked_inputs.accesses),
                "global_snapshots": sorted(global_names),
            }
        self.last_trace = trace
        return time.perf_counter() - wall_start, time.process_time() - cpu_start

    def _traced_graph(self) -> DependencyGraph:
        evidence = DependencyEvidence(EvidenceState.EXECUTION_OBSERVED, "Dynamic dictionary trace")
        global_evidence = DependencyEvidence(EvidenceState.EXECUTION_OBSERVED, "Global value snapshot")
        producers = []
        for name in self.original_graph.topological_order:
            original = self.original_graph.producers[name]
            coordinates = set(self.reads[name])
            coordinates.update(self._global_key(global_name) for global_name in self.global_names[name])
            producers.append(Producer(
                name=name, produce=original.produce,
                reads=tuple(sorted(coordinates)),
                predecessors=tuple(sorted(self.predecessors[name])),
                implementation=original.implementation,
                contract=original.contract,
                coordinate_evidence={
                    coordinate: global_evidence if coordinate.startswith("__tcad_global__") else evidence
                    for coordinate in coordinates},
                predecessor_evidence={predecessor: evidence for predecessor in self.predecessors[name]},
                unresolved_accesses=original.unresolved_accesses,
                stochastic=original.stochastic,
            ))
        return DependencyGraph(producers)

    def _enriched_configuration(self, configuration: dict) -> dict:
        enriched = copy.deepcopy(configuration)
        for name in self.original_graph.topological_order:
            function = self.original_graph.producers[name].produce
            for global_name in self.global_names[name]:
                enriched[self._global_key(global_name)] = copy.deepcopy(
                    function.__globals__[global_name])
        return enriched

    def execute(self, configuration: dict) -> RunResult:
        trace_wall, trace_cpu = self._trace(configuration)
        graph = self._traced_graph()
        result = IncrementalEngine(graph, self.store, self.environment).execute(
            self._enriched_configuration(configuration))
        result.mode = "dynamic_dependency_trace"
        result.metrics["trace_wall_s"] = trace_wall
        result.metrics["trace_cpu_s"] = trace_cpu
        result.metrics["total_wall_s"] += trace_wall
        result.metrics["total_cpu_s"] += trace_cpu
        result.metrics["stages"]["execution"]["wall_s"] += trace_wall
        result.metrics["stages"]["execution"]["cpu_s"] += trace_cpu
        result.metrics["dependency_trace"] = self.last_trace
        result.metrics["cumulative_reads"] = {
            name: sorted(reads) for name, reads in self.reads.items()}
        result.metrics["global_snapshots"] = {
            name: sorted(global_names) for name, global_names in self.global_names.items()}
        return result
