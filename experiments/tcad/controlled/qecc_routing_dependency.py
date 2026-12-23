"""Controlled replay of a hidden module-global dependency in qecc_routing."""
from __future__ import annotations

import ast
import dis
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import stim

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = PROJECT / "third_party/qecc_routing-4ef18121c39492414b85ff36b3a61c83f9ebf95f/src_py/bivariate-bicycle/general.py"
OUT = PROJECT / "research/tcad-incremental-2026-12-20/results/qecc-routing/dependency-replay-v3.json"
SEED = 20261220
ROUTING_INTERVAL = 5
IDLE_ERROR_LEVELS = (0.0002, 0.0005, 0.001)
ROUNDS = (10, 20)
SHOTS = 128


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def execute_original_module_prefix():
    text = SOURCE.read_text(encoding="utf-8")
    marker = "\nlr_time = 5"
    if marker not in text:
        raise RuntimeError("Pinned qecc_routing simulation boundary changed")
    # The upstream file starts a million-shot top-level experiment after this
    # boundary. Execute its original declarations and Simulation class only.
    namespace = {"__file__": str(SOURCE), "__name__": "qecc_routing_replay"}
    sys.path.insert(0, str(SOURCE.parent))
    exec(compile(text.split(marker, 1)[0], str(SOURCE), "exec"), namespace)
    return namespace


def produce(namespace, rounds: int, idle_error: float) -> dict:
    namespace["idle_error"] = idle_error
    np.random.seed(SEED)
    started = time.perf_counter()
    circuit = namespace["Simulation"](rounds, ROUTING_INTERVAL)
    circuit.simulate()
    stim_circuit = circuit.c
    dem = stim_circuit.detector_error_model()
    det, obs = stim_circuit.compile_detector_sampler(seed=SEED).sample(
        shots=SHOTS, separate_observables=True
    )
    return {
        "circuit": sha(str(stim_circuit).encode("utf-8")),
        "dem": sha(str(dem).encode("utf-8")),
        "detectors": sha(np.ascontiguousarray(det).tobytes()),
        "observables": sha(np.ascontiguousarray(obs).tobytes()),
        "num_qubits": stim_circuit.num_qubits,
        "num_detectors": stim_circuit.num_detectors,
        "num_observables": stim_circuit.num_observables,
        "elapsed_s": time.perf_counter() - started,
    }


def trace_runtime_globals(namespace, rounds: int, idle_error: float) -> list[dict]:
    namespace["idle_error"] = idle_error
    np.random.seed(SEED)
    reads: set[tuple[str, int]] = set()
    instruction_maps: dict[object, dict[int, dis.Instruction]] = {}

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != str(SOURCE):
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            mapping = instruction_maps.get(frame.f_code)
            if mapping is None:
                mapping = {instruction.offset: instruction
                           for instruction in dis.get_instructions(frame.f_code)}
                instruction_maps[frame.f_code] = mapping
            instruction = mapping.get(frame.f_lasti)
            if instruction is not None and instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}:
                reads.add((instruction.argval, frame.f_lineno))
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        simulation = namespace["Simulation"](rounds, ROUTING_INTERVAL)
        simulation.simulate()
    finally:
        sys.settrace(previous)
    return [{"name": name, "line": line} for name, line in sorted(reads)]


def main() -> None:
    namespace = execute_original_module_prefix()
    source_text = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    idle_reads = [n.lineno for n in ast.walk(tree)
                  if isinstance(n, ast.Name) and n.id == "idle_error" and isinstance(n.ctx, ast.Load)]
    runtime_reads = trace_runtime_globals(namespace, ROUNDS[0], IDLE_ERROR_LEVELS[0])
    results = []
    # Warm one declared-key cache for each round count. Then vary the omitted
    # global input while holding every other declared input fixed.
    for rounds in ROUNDS:
        incomplete_cache: dict[tuple[int, int, int], dict] = {}
        recovered_cache: dict[tuple[int, int, int, float], dict] = {}
        for idle_error in IDLE_ERROR_LEVELS + (IDLE_ERROR_LEVELS[0],):
            declared_key = (rounds, ROUTING_INTERVAL, SEED)
            full_key = (*declared_key, idle_error)
            cache_hit = declared_key in incomplete_cache
            if declared_key not in incomplete_cache:
                incomplete_cache[declared_key] = produce(namespace, rounds, idle_error)
            reused = incomplete_cache[declared_key]
            direct = produce(namespace, rounds, idle_error)
            if full_key not in recovered_cache:
                recovered_cache[full_key] = direct
            recovered = recovered_cache[full_key]
            results.append({
                "rounds": rounds,
                "idle_error": idle_error,
                "incomplete_cache_hit": cache_hit,
                "incomplete_matches_direct": reused["circuit"] == direct["circuit"],
                "recovered_matches_direct": recovered["circuit"] == direct["circuit"],
                "reused": reused,
                "direct": direct,
                "recovered": recovered,
            })
    source_bytes = SOURCE.read_bytes()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "project": "qecc_routing bivariate-bicycle circuit-level simulator",
        "source": str(SOURCE.relative_to(PROJECT)),
        "source_sha256": sha(source_bytes),
        "method": "original upstream Simulation class, with its million-iteration top-level loop excluded",
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "stim": stim.__version__, "numpy": np.__version__},
        "seed": SEED,
        "shots": SHOTS,
        "rounds": list(ROUNDS),
        "routing_interval": ROUTING_INTERVAL,
        "idle_error_levels": list(IDLE_ERROR_LEVELS),
        "static_global_read_lines": idle_reads,
        "runtime_global_reads": runtime_reads,
        "records": results,
    }
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"records": len(results),
                      "stale_on_changed_idle_error": sum(not r["incomplete_matches_direct"] for r in results),
                      "recovery_equal": all(r["recovered_matches_direct"] for r in results),
                      "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
