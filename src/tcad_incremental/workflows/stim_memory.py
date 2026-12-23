from __future__ import annotations

import math

import numpy as np
import pymatching
import stim

from ..evidence import DependencyGraph, Producer, UnresolvedAccess

DEFAULT_CONFIGURATION = {
    "distance": 3,
    "rounds": 3,
    "physical_error_rate": 0.001,
    "decompose_errors": True,
    "shots": 256,
    "sampler_seed": 7,
}


def build_circuit(configuration: dict, inputs: dict) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=configuration["distance"],
        rounds=configuration["rounds"],
        after_clifford_depolarization=configuration["physical_error_rate"],
    )


def build_dem(configuration: dict, inputs: dict) -> stim.DetectorErrorModel:
    return inputs["circuit"].detector_error_model(
        decompose_errors=configuration["decompose_errors"])


def sample_circuit(configuration: dict, inputs: dict) -> dict:
    sampler = inputs["circuit"].compile_detector_sampler(
        seed=configuration["sampler_seed"])
    detectors, observables = sampler.sample(
        shots=configuration["shots"], separate_observables=True)
    return {
        "detectors": np.ascontiguousarray(detectors, dtype=np.uint8),
        "observables": np.ascontiguousarray(observables, dtype=np.uint8),
    }


def decode_samples(configuration: dict, inputs: dict) -> np.ndarray:
    matching = pymatching.Matching.from_detector_error_model(inputs["dem"])
    detectors = inputs["samples"]["detectors"]
    predictions = np.empty(
        (detectors.shape[0], inputs["dem"].num_observables), dtype=np.uint8)
    for index in range(detectors.shape[0]):
        predictions[index] = matching.decode(detectors[index])
    return predictions


def _wilson(errors: int, shots: int) -> tuple[float, float]:
    z = 1.959963984540054
    denominator = 1.0 + z * z / shots
    center = (errors / shots + z * z / (2 * shots)) / denominator
    half = z * math.sqrt(
        errors / shots * (1 - errors / shots) / shots
        + z * z / (4 * shots * shots)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def summarize_logical_failures(configuration: dict, inputs: dict) -> dict:
    observables = inputs["samples"]["observables"]
    predictions = inputs["predictions"]
    failures = np.any(predictions != observables, axis=1).astype(np.uint8)
    errors = int(failures.sum())
    shots = int(failures.shape[0])
    low, high = _wilson(errors, shots)
    return {
        "failures": failures,
        "errors": errors,
        "shots": shots,
        "logical_failure_rate": errors / shots,
        "wilson95_low": low,
        "wilson95_high": high,
    }


def _samples_contract(artifact: object) -> bool:
    return (isinstance(artifact, dict)
            and artifact["detectors"].ndim == 2
            and artifact["observables"].ndim == 2
            and artifact["detectors"].shape[0] == artifact["observables"].shape[0])


def _predictions_contract(artifact: object) -> bool:
    return isinstance(artifact, np.ndarray) and artifact.ndim == 2 and artifact.shape[0] > 0


def _summary_contract(artifact: object) -> bool:
    return (isinstance(artifact, dict)
            and artifact["failures"].ndim == 1
            and artifact["errors"] == int(artifact["failures"].sum())
            and artifact["shots"] == artifact["failures"].shape[0])


def make_stim_memory_graph(declaration: str = "complete") -> DependencyGraph:
    if declaration not in {"complete", "missing_noise", "unresolved", "unresolved_missing_noise"}:
        raise ValueError(f"Unknown declaration variant: {declaration}")
    circuit_reads = ["distance", "rounds", "physical_error_rate"]
    if declaration in {"missing_noise", "unresolved_missing_noise"}:
        circuit_reads.remove("physical_error_rate")
    unresolved = ()
    if declaration in {"unresolved", "unresolved_missing_noise"}:
        unresolved = (UnresolvedAccess(
            "stim_memory.build_circuit.dynamic_helper",
            "Injected unresolved configuration access"),)
    producers = [
        Producer(
            "circuit", build_circuit, reads=tuple(circuit_reads),
            implementation="stim-memory-circuit-v1",
            contract=lambda value: isinstance(value, stim.Circuit),
            unresolved_accesses=unresolved),
        Producer(
            "dem", build_dem, reads=("decompose_errors",), predecessors=("circuit",),
            implementation="stim-memory-dem-v1",
            contract=lambda value: isinstance(value, stim.DetectorErrorModel)),
        Producer(
            "samples", sample_circuit, reads=("shots", "sampler_seed"),
            predecessors=("circuit",), implementation="stim-memory-samples-v1",
            contract=_samples_contract, stochastic=True),
        Producer(
            "predictions", decode_samples, predecessors=("dem", "samples"),
            implementation="pymatching-predictions-v1", contract=_predictions_contract),
        Producer(
            "logical_failure", summarize_logical_failures,
            predecessors=("predictions", "samples"),
            implementation="shot-level-logical-failure-v1", contract=_summary_contract),
    ]
    return DependencyGraph(producers)


def required_configuration_reads() -> dict[str, tuple[str, ...]]:
    graph = make_stim_memory_graph("complete")
    required = {}
    for name in graph.topological_order:
        producer = graph.producers[name]
        coordinates = set(producer.reads)
        for predecessor in producer.predecessors:
            coordinates.update(required[predecessor])
        required[name] = tuple(sorted(coordinates))
    return required
