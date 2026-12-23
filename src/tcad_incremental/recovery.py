from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass, replace

from .evidence import DependencyEvidence, DependencyGraph, EvidenceState, Producer, UnresolvedAccess
from .baselines.dynamic import _global_reads


@dataclass
class SourceAudit:
    graph: DependencyGraph
    predicted_reads: dict[str, set[str]]
    unresolved: dict[str, tuple[UnresolvedAccess, ...]]
    global_reads: dict[str, set[str]]


def _string_slice(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


class ConfigurationVisitor(ast.NodeVisitor):
    def __init__(self, configuration_name: str, inputs_name: str):
        self.configuration_name = configuration_name
        self.inputs_name = inputs_name
        self.coordinates = set()
        self.predecessors = set()
        self.unresolved = []

    def visit_Subscript(self, node: ast.Subscript):
        if isinstance(node.value, ast.Name):
            if node.value.id == self.configuration_name:
                coordinate = _string_slice(node.slice)
                if coordinate is None:
                    self.unresolved.append("dynamic configuration subscript")
                else:
                    self.coordinates.add(coordinate)
            elif node.value.id == self.inputs_name:
                predecessor = _string_slice(node.slice)
                if predecessor is None:
                    self.unresolved.append("dynamic predecessor subscript")
                else:
                    self.predecessors.add(predecessor)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            owner = node.func.value.id
            if node.func.attr == "get" and owner == self.configuration_name and node.args:
                coordinate = _string_slice(node.args[0])
                if coordinate is None:
                    self.unresolved.append("dynamic configuration get")
                else:
                    self.coordinates.add(coordinate)
        if isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "globals", "locals", "vars"}:
                self.unresolved.append(f"dynamic Python construct: {node.func.id}")
            if node.func.id == "getattr" and len(node.args) >= 2:
                coordinate = _string_slice(node.args[1])
                if coordinate is None:
                    self.unresolved.append("dynamic getattr")
                elif isinstance(node.args[0], ast.Name) and node.args[0].id == self.configuration_name:
                    self.coordinates.add(coordinate)
        self.generic_visit(node)


def audit_producer(producer: Producer) -> tuple[set[str], set[str], tuple[UnresolvedAccess, ...], set[str]]:
    function = producer.produce
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)
    parameters = list(inspect.signature(function).parameters)
    configuration_name = parameters[0] if parameters else "configuration"
    inputs_name = parameters[1] if len(parameters) > 1 else "inputs"
    visitor = ConfigurationVisitor(configuration_name, inputs_name)
    visitor.visit(tree)
    unresolved = tuple(UnresolvedAccess(
        f"{function.__module__}.{function.__qualname__}", reason)
        for reason in sorted(set(visitor.unresolved)))
    return visitor.coordinates, visitor.predecessors, unresolved, _global_reads(function)


def audit_graph(incomplete: DependencyGraph) -> SourceAudit:
    producers = []
    predicted = {}
    unresolved_report = {}
    global_report = {}
    source_evidence = DependencyEvidence(EvidenceState.SOURCE_DERIVED, "AST configuration/input read audit")
    for name in incomplete.topological_order:
        original = incomplete.producers[name]
        coordinates, predecessors, unresolved, global_reads = audit_producer(original)
        recovered_coordinates = set(original.reads) | coordinates
        recovered_coordinates.update(f"__tcad_global__{global_name}" for global_name in global_reads)
        recovered_predecessors = set(original.predecessors) | predecessors
        all_unresolved = tuple(original.unresolved_accesses) + unresolved
        predicted[name] = recovered_coordinates
        unresolved_report[name] = all_unresolved
        global_report[name] = global_reads
        producers.append(replace(
            original,
            reads=tuple(sorted(recovered_coordinates)),
            predecessors=tuple(sorted(recovered_predecessors)),
            coordinate_evidence={**original.coordinate_evidence,
                                 **{coordinate: source_evidence for coordinate in coordinates}},
            predecessor_evidence={**original.predecessor_evidence,
                                  **{predecessor: source_evidence for predecessor in predecessors}},
            unresolved_accesses=all_unresolved,
        ))
    return SourceAudit(DependencyGraph(producers), predicted, unresolved_report, global_report)
