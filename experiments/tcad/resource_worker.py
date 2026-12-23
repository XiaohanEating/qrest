from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from tcad_incremental import ArtifactStore, IncrementalEngine
from tcad_incremental.baselines import DirectNativeExecutor, DynamicDependencyTraceExecutor, WholeConfigurationCacheExecutor
from tcad_incremental.baselines.joblib_instrumented import InstrumentedJoblibMemoryExecutor
from tcad_incremental.metrics import peak_rss_bytes
from tcad_incremental.workflows.quits_memory import make_quits_memory_graph
from tcad_incremental.workflows.stim_memory import make_stim_memory_graph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    configuration = json.loads(args.configuration.read_text(encoding="utf-8"))
    graph = make_stim_memory_graph() if args.project == "Stim" else make_quits_memory_graph()
    environment = "independent-process-resource-check"
    if args.method == "direct_native":
        executor = DirectNativeExecutor(graph, environment)
    elif args.method == "ours":
        executor = IncrementalEngine(graph, ArtifactStore(args.work / "ours"), environment)
    elif args.method == "whole_configuration":
        executor = WholeConfigurationCacheExecutor(graph, ArtifactStore(args.work / "whole"), environment)
    elif args.method == "dynamic_trace":
        executor = DynamicDependencyTraceExecutor(graph, ArtifactStore(args.work / "dynamic"), environment)
    elif args.method == "joblib_memory":
        executor = InstrumentedJoblibMemoryExecutor(graph, args.work / "joblib", environment)
    else:
        raise ValueError(args.method)
    first = executor.execute(configuration)
    second = executor.execute(configuration)
    record = {
        "status": "completed", "pid": os.getpid(), "method": args.method, "project": args.project,
        "configuration": configuration, "peak_rss_bytes": peak_rss_bytes(),
        "first_metrics": first.metrics, "second_metrics": second.metrics,
        "environment": {"python": sys.version,
                        "packages": {name: importlib.metadata.version(name)
                                     for name in ("numpy", "stim", "pymatching", "joblib")}},
    }
    (args.work / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "pid": record["pid"], "peak_rss_bytes": record["peak_rss_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
