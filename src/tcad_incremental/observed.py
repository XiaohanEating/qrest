"""Serial runtime read evidence. No access to evaluator labels."""
from dataclasses import replace
from time import perf_counter

from .baselines.dynamic import AccessTrackingDict
from .engine import IncrementalEngine
from .evidence import DependencyGraph
from .serialization import canonical_bytes
from .store import ArtifactStore


class ObservedStore(ArtifactStore):
    """Persist reads in the same atomic envelope as the generated value."""

    def instrument(self, producer):
        def produce(configuration, inputs):
            tracked = AccessTrackingDict(configuration)
            value = producer.produce(tracked, inputs)
            self.pending = (producer.name, sorted(tracked.accesses))
            return value
        return replace(producer, produce=produce)

    def put(self, cache_key, value, provenance, run_id=None):
        name, coordinates = self.pending
        if name != provenance["producer"]:
            raise RuntimeError("Read observations belong to a different producer")
        provenance["observed_reads"] = coordinates
        return super().put(cache_key, value, provenance, run_id)


def audit_hits(result):
    """Flag changed inputs to the actual cached producer, not its descendants."""
    changes, unknown = [], []
    for name, node in result.nodes.items():
        if node["status"] != "reused":
            continue
        record = result.provenance[name]
        if "observed_reads" not in record:
            unknown.append(name)
            continue
        old = record["configuration"]
        new = result.configuration
        for key in record["observed_reads"]:
            if (key in old) != (key in new) or canonical_bytes(old.get(key)) != canonical_bytes(new.get(key)):
                changes.append([name, key])
        for parent, identity in record["predecessors"].items():
            if result.provenance[parent]["artifact_id"] != identity:
                changes.append([name, parent])
    return {"changes": changes, "missing_trace": unknown}


class ObservedExecutor:
    def __init__(self, graph, path, environment, enabled=True):
        self.enabled = enabled
        if enabled:
            store = ObservedStore(path)
            graph = DependencyGraph([store.instrument(p) for p in graph.producers.values()])
            environment += ";observed-direct-reads=1"
        else:
            store = ArtifactStore(path)
        self.engine = IncrementalEngine(graph, store, environment)

    def execute(self, configuration, repair_on_alert=False):
        result = self.engine.execute(configuration)
        start = perf_counter()
        audit = audit_hits(result) if self.enabled else None
        result.metrics["observed_audit_s"] = perf_counter() - start
        result.metrics["observed_audit"] = audit
        if repair_on_alert and audit:
            affected = {entry[0] for entry in audit["changes"]} | set(audit["missing_trace"])
            if affected:
                repair_start = perf_counter()
                repaired = self.engine.execute(configuration, force_nodes=affected)
                repaired.metrics["repair_wall_s"] = perf_counter() - repair_start
                repaired.metrics["repair_forced_nodes"] = sorted(affected)
                repaired.metrics["pre_repair_audit"] = audit
                repaired.metrics["initial_attempt_wall_s"] = result.metrics["total_wall_s"]
                repaired.metrics["total_wall_s"] += result.metrics["total_wall_s"]
                audit_start = perf_counter()
                repaired.metrics["observed_audit"] = audit_hits(repaired) if self.enabled else None
                repaired.metrics["observed_audit_s"] = result.metrics["observed_audit_s"] + perf_counter() - audit_start
                repaired.metrics["repair_attempts"] = 1
                return repaired
        result.metrics["repair_wall_s"] = 0.0
        result.metrics["repair_forced_nodes"] = []
        result.metrics["repair_attempts"] = 0
        return result

