from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from tcad_incremental import ArtifactStore, IncrementalEngine
from tcad_incremental.baselines import DirectNativeExecutor
from tcad_incremental.workflows.quits_memory import make_quits_memory_graph


def output_hash(result):
    arrays = [result.artifacts["samples"]["observables"], result.artifacts["predictions"],
              result.artifacts["logical_failure"]["failures"]]
    return hashlib.sha256(b"".join(array.tobytes() for array in arrays)).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order", choices=("AB", "BA"), required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    phase3 = json.loads((PROJECT / "research/tcad-incremental-2026-12-20/results/phase3/phase3-results.json").read_text(encoding="utf-8"))
    designs = [row for row in phase3["design"]["designs"]
               if row["project"] == "Quits" and row["configuration"]["code"] == "QLP"
               and "constraint_factorial" in row["source"].split("|")]
    graph = make_quits_memory_graph()
    executors = {"direct": DirectNativeExecutor(graph, "campaign-repetition"),
                 "ours": IncrementalEngine(graph, ArtifactStore(args.work / "ours"), "campaign-repetition")}
    methods = ("direct", "ours") if args.order == "AB" else ("ours", "direct")
    times = {}
    hashes = {}
    for method in methods:
        start = time.perf_counter()
        hashes[method] = {}
        for design in designs:
            result = executors[method].execute(design["configuration"])
            hashes[method][design["id"]] = output_hash(result)
        times[method] = time.perf_counter() - start
    mismatches = [design["id"] for design in designs
                  if hashes["direct"][design["id"]] != hashes["ours"][design["id"]]]
    record = {"status": "completed", "method_order": methods, "designs": len(designs),
              "times": times, "ratio_ours_direct": times["ours"] / times["direct"],
              "scientific_mismatches": mismatches, "output_hashes": hashes}
    (args.work / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "ratio": record["ratio_ours_direct"],
                      "mismatches": len(mismatches)}))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
