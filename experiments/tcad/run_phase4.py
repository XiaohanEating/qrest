from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental import ArtifactStore, IncrementalEngine, compare_runs, full_rerun
from tcad_incremental.baselines import (
    DirectNativeExecutor,
    DynamicDependencyTraceExecutor,
    JoblibMemoryExecutor,
    WholeConfigurationCacheExecutor,
)
from tcad_incremental.workflows.quits_memory import make_quits_memory_graph
from tcad_incremental.workflows.stim_memory import make_stim_memory_graph

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/phase4"
ORIGINAL_METHODS = ("direct_native", "full_rerun_materialized", "whole_configuration",
                    "joblib_memory", "declared_dag", "dynamic_trace", "ours")
OTHER_METHODS = ("direct_native", "ours")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="pending-", delete=False,
                                         mode="w", encoding="utf-8") as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def source_records():
    files = set((SRC / "tcad_incremental").rglob("*.py"))
    files.update(HERE.glob("*.py"))
    files.add(RESEARCH / "scripts" / "verify_phase4.py")
    return [{"path": path.relative_to(PROJECT).as_posix(), "sha256": sha256(path)}
            for path in sorted(files)]


def graph_for(project: str):
    return make_stim_memory_graph() if project == "Stim" else make_quits_memory_graph()


def logical_summary(result):
    summary = result.artifacts["logical_failure"]
    return {key: summary[key] for key in (
        "errors", "shots", "logical_failure_rate", "wilson95_low", "wilson95_high")}


def array_sha(array) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


class Executors:
    def __init__(self, order: str, project: str, environment: str):
        self.graph = graph_for(project)
        self.environment = environment
        root = OUT / "stores" / order / project
        self.direct = DirectNativeExecutor(self.graph, environment)
        self.methods = {
            "whole_configuration": WholeConfigurationCacheExecutor(
                self.graph, ArtifactStore(root / "whole"), environment),
            "joblib_memory": JoblibMemoryExecutor(self.graph, root / "joblib", environment),
            "declared_dag": IncrementalEngine(
                self.graph, ArtifactStore(root / "declared"), environment),
            "dynamic_trace": DynamicDependencyTraceExecutor(
                self.graph, ArtifactStore(root / "dynamic"), environment),
            "ours": IncrementalEngine(
                self.graph, ArtifactStore(root / "ours"), environment),
        }

    def execute(self, method: str, design: dict, order: str):
        if method == "direct_native":
            return self.direct.execute(design["configuration"])
        if method == "full_rerun_materialized":
            return full_rerun(
                self.graph, design["configuration"],
                OUT / "stores" / order / design["project"] / "full" / design["id"], self.environment)
        return self.methods[method].execute(design["configuration"])


def job_identifier(order: str, design_id: str, index: int) -> str:
    return f"{design_id}-occurrence-{index:03d}" if order == "revisit" else design_id


def record_path(order: str, method: str, job_id: str) -> Path:
    return OUT / "records" / order / method / f"{job_id}.json"


def raw_path(order: str, method: str, job_id: str) -> Path:
    return OUT / "raw" / order / method / f"{job_id}.npz"


def valid_record(order: str, method: str, design_id: str) -> bool:
    path = record_path(order, method, design_id)
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if record.get("status") == "failed":
        return True
    raw = raw_path(order, method, design_id)
    return record.get("status") == "completed" and raw.is_file()


def save_run(order: str, method: str, design: dict, result, reference, job_id: str) -> dict:
    raw = raw_path(order, method, job_id)
    raw.parent.mkdir(parents=True, exist_ok=True)
    observables = result.artifacts["samples"]["observables"]
    predictions = result.artifacts["predictions"]
    failures = result.artifacts["logical_failure"]["failures"]
    np.savez_compressed(raw, observables=observables, predictions=predictions, failures=failures)
    comparison = compare_runs(reference, result)
    record = {
        "status": "completed", "order": order, "method": method, "job_id": job_id,
        "design_id": design["id"], "project": design["project"], "split": design["split"],
        "source": design["source"], "configuration": design["configuration"],
        "metrics": result.metrics, "nodes": result.nodes,
        "comparison": comparison, "logical_failure": logical_summary(result),
        "array_hashes": {"observables": array_sha(observables), "predictions": array_sha(predictions),
                         "failures": array_sha(failures)},
        "raw_file": raw.relative_to(OUT).as_posix(),
    }
    atomic_json(record_path(order, method, job_id), record)
    return record


def save_failure(order: str, method: str, design: dict, exc: Exception, job_id: str) -> None:
    atomic_json(record_path(order, method, job_id), {
        "status": "failed", "order": order, "method": method, "design_id": design["id"], "job_id": job_id,
        "project": design["project"], "split": design["split"],
        "configuration": design["configuration"],
        "error": f"{type(exc).__name__}: {exc}",
    })


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    phase3 = json.loads((RESEARCH / "results/phase3/phase3-results.json").read_text(encoding="utf-8"))
    designs = phase3["design"]["designs"]
    by_id = {design["id"]: design for design in designs}
    orders = phase3["design"]["orders"]
    environment = ";".join(f"{name}={importlib.metadata.version(name)}"
                           for name in ("numpy", "stim", "pymatching", "quits", "joblib"))
    metadata = {
        "protocol": "research/tcad-incremental-2026-12-20/phase4-protocol.md",
        "protocol_sha256": sha256(RESEARCH / "phase4-protocol.md"),
        "phase3_sha256": sha256(RESEARCH / "results/phase3/phase3-results.json"),
        "environment": {"python": sys.version, "platform": platform.platform(), "id": environment},
        "source_files": source_records(), "expected_jobs": 2486,
        "occurrence_identity": "Every revisit occurrence has a distinct job_id and raw artifact",
        "timing": "Serial execution; raw NPZ writing outside method timers",
    }
    metadata_path = OUT / "metadata.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Phase 4 metadata changed; use a new output directory")
    else:
        atomic_json(metadata_path, metadata)
    completed = 0
    failed = 0
    started = time.perf_counter()
    for order, design_ids in orders.items():
        methods = ORIGINAL_METHODS if order == "original" else OTHER_METHODS
        executors = {}
        for index, design_id in enumerate(design_ids):
            job_id = job_identifier(order, design_id, index)
            design = by_id[design_id]
            project = design["project"]
            if project not in executors:
                executors[project] = Executors(order, project, environment)
            direct_result = None
            if any(method != "direct_native" and not valid_record(order, method, job_id)
                   for method in methods):
                direct_result = executors[project].execute("direct_native", design, order)
            for method in methods:
                if valid_record(order, method, job_id):
                    completed += 1
                    continue
                try:
                    if method == "direct_native":
                        result = direct_result or executors[project].execute(method, design, order)
                        reference = result
                    else:
                        result = executors[project].execute(method, design, order)
                        reference = direct_result
                    save_run(order, method, design, result, reference, job_id)
                    completed += 1
                except Exception as exc:
                    save_failure(order, method, design, exc, job_id)
                    completed += 1
                    failed += 1
            if (index + 1) % 10 == 0:
                atomic_json(OUT / "run-state.json", {
                    "completed_or_skipped": completed, "failed_this_run": failed,
                    "expected_jobs": 2486, "elapsed_s": time.perf_counter() - started,
                    "current_order": order, "current_index": index + 1,
                })
                print(f"phase4 {completed}/2486 order={order} index={index + 1} failures={failed}", flush=True)
    atomic_json(OUT / "run-state.json", {
        "completed_or_skipped": completed, "failed_this_run": failed,
        "expected_jobs": 2486, "elapsed_s": time.perf_counter() - started,
        "status": "finished",
    })
    print(json.dumps({"status": "finished", "jobs": completed, "failed_this_run": failed,
                      "elapsed_s": time.perf_counter() - started}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
