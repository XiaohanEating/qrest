from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .serialization import function_fingerprint


class EvidenceState(str, Enum):
    DECLARED = "Declared"
    SOURCE_DERIVED = "Source-derived"
    EXECUTION_OBSERVED = "Execution-observed"
    COUNTEREXAMPLE_CONFIRMED = "Counterexample-confirmed"
    UNRESOLVED = "Unresolved"
    CONFLICTING = "Conflicting"


@dataclass(frozen=True)
class DependencyEvidence:
    state: EvidenceState = EvidenceState.DECLARED
    detail: str = ""

    def to_record(self) -> dict:
        return {"state": self.state.value, "detail": self.detail}


@dataclass(frozen=True)
class UnresolvedAccess:
    location: str
    reason: str

    def to_record(self) -> dict:
        return {"location": self.location, "reason": self.reason}


@dataclass
class Producer:
    name: str
    produce: Callable[[dict, dict], object]
    reads: tuple[str, ...] = ()
    predecessors: tuple[str, ...] = ()
    implementation: str = ""
    contract: Callable[[object], bool] | None = None
    coordinate_evidence: dict[str, DependencyEvidence] = field(default_factory=dict)
    predecessor_evidence: dict[str, DependencyEvidence] = field(default_factory=dict)
    unresolved_accesses: tuple[UnresolvedAccess, ...] = ()
    stochastic: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Producer name cannot be empty")
        if len(set(self.reads)) != len(self.reads):
            raise ValueError(f"Duplicate coordinate read in {self.name}")
        if len(set(self.predecessors)) != len(self.predecessors):
            raise ValueError(f"Duplicate predecessor in {self.name}")
        if self.name in self.predecessors:
            raise ValueError(f"Self-dependency in {self.name}")
        if not self.implementation:
            self.implementation = function_fingerprint(self.produce)
        if self.contract is None:
            self.contract = lambda artifact: True
        unknown_coordinates = set(self.coordinate_evidence) - set(self.reads)
        unknown_predecessors = set(self.predecessor_evidence) - set(self.predecessors)
        if unknown_coordinates or unknown_predecessors:
            raise ValueError(
                f"Evidence without a dependency in {self.name}: "
                f"coordinates={sorted(unknown_coordinates)}, predecessors={sorted(unknown_predecessors)}")

    def coordinate(self, name: str) -> DependencyEvidence:
        return self.coordinate_evidence.get(name, DependencyEvidence())

    def predecessor(self, name: str) -> DependencyEvidence:
        return self.predecessor_evidence.get(name, DependencyEvidence())

    @property
    def conservative_rebuild_required(self) -> bool:
        uncertain = {EvidenceState.UNRESOLVED, EvidenceState.CONFLICTING}
        evidence = [self.coordinate(name) for name in self.reads]
        evidence += [self.predecessor(name) for name in self.predecessors]
        return bool(self.unresolved_accesses) or any(item.state in uncertain for item in evidence)

    def evidence_record(self) -> dict:
        return {
            "coordinates": {name: self.coordinate(name).to_record() for name in self.reads},
            "predecessors": {name: self.predecessor(name).to_record() for name in self.predecessors},
            "unresolved_accesses": [item.to_record() for item in self.unresolved_accesses],
            "conservative_rebuild_required": self.conservative_rebuild_required,
        }


class DependencyGraph:
    def __init__(self, producers: list[Producer] | tuple[Producer, ...]):
        self.producers = {producer.name: producer for producer in producers}
        if len(self.producers) != len(producers):
            raise ValueError("Duplicate producer name")
        for producer in producers:
            missing = set(producer.predecessors) - self.producers.keys()
            if missing:
                raise ValueError(f"Unknown predecessors for {producer.name}: {sorted(missing)}")
        self._order = self._topological_order()
        self._dependents = {name: [] for name in self.producers}
        for producer in producers:
            for predecessor in producer.predecessors:
                self._dependents[predecessor].append(producer.name)

    @property
    def topological_order(self) -> tuple[str, ...]:
        return self._order

    def _topological_order(self) -> tuple[str, ...]:
        indegree = {name: len(producer.predecessors) for name, producer in self.producers.items()}
        ready = [name for name in self.producers if indegree[name] == 0]
        order = []
        while ready:
            name = ready.pop(0)
            order.append(name)
            for other in self.producers.values():
                if name in other.predecessors:
                    indegree[other.name] -= 1
                    if indegree[other.name] == 0:
                        ready.append(other.name)
        if len(order) != len(self.producers):
            raise ValueError("Dependency graph contains a cycle")
        return tuple(order)

    def descendants(self, seeds: set[str]) -> set[str]:
        reached = set(seeds)
        stack = list(seeds)
        while stack:
            name = stack.pop()
            for dependent in self._dependents[name]:
                if dependent not in reached:
                    reached.add(dependent)
                    stack.append(dependent)
        return reached

    @property
    def conservative_closure(self) -> set[str]:
        seeds = {name for name, producer in self.producers.items()
                 if producer.conservative_rebuild_required}
        return self.descendants(seeds)

    def evidence_report(self) -> dict:
        return {name: self.producers[name].evidence_record() for name in self.topological_order}
