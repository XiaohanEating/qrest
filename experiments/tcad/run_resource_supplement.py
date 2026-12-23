from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/resource-supplement"
METHODS = ("direct_native", "ours", "whole_configuration", "dynamic_trace", "joblib_memory")


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION
    from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION
    cases = {
        "stim-d3": ("Stim", dict(DEFAULT_CONFIGURATION, distance=3, physical_error_rate=0.05, shots=1024)),
        "stim-d5": ("Stim", dict(DEFAULT_CONFIGURATION, distance=5, physical_error_rate=0.0123456789, shots=1024)),
        "quits-bb": ("Quits", dict(DEFAULT_QUITS_CONFIGURATION, code="BB", decoder="BP-OSD",
                                    decompose_errors=False, shots=64)),
        "quits-hgp": ("Quits", dict(DEFAULT_QUITS_CONFIGURATION, code="HGP", decoder="PyMatching",
                                     decompose_errors=True, shots=64)),
        "quits-qlp": ("Quits", dict(DEFAULT_QUITS_CONFIGURATION, code="QLP", decoder="BP-OSD",
                                     decompose_errors=False, shots=256)),
    }
    rows = []
    environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    for case_name, (project, configuration) in cases.items():
        config_path = OUT / f"{case_name}-configuration.json"
        config_path.write_text(json.dumps(configuration), encoding="utf-8")
        for method in METHODS:
            for repetition in range(3):
                work = OUT / "processes" / case_name / method / str(repetition)
                work.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(HERE / "resource_worker.py"), "--method", method,
                           "--project", project, "--configuration", str(config_path), "--work", str(work)]
                result = subprocess.run(command, cwd=PROJECT, env=environment,
                                        capture_output=True, text=True, timeout=180)
                (work / "stdout.log").write_text(result.stdout, encoding="utf-8")
                (work / "stderr.log").write_text(result.stderr, encoding="utf-8")
                if result.returncode != 0:
                    row = {"status": "failed", "case": case_name, "method": method,
                           "repetition": repetition, "exit_code": result.returncode}
                else:
                    row = json.loads((work / "result.json").read_text(encoding="utf-8"))
                    row.update(case=case_name, repetition=repetition)
                rows.append(row)
                print(f"resource {case_name}/{method}/{repetition}: {row['status']}", flush=True)
    summary = {}
    for case_name in cases:
        for method in METHODS:
            selected = [row for row in rows if row["case"] == case_name and row["method"] == method
                        and row["status"] == "completed"]
            if not selected:
                continue
            memory = [row["peak_rss_bytes"] for row in selected]
            summary[f"{case_name}:{method}"] = {
                "processes": len(selected), "peak_rss_median_bytes": float(np.median(memory)),
                "peak_rss_min_bytes": min(memory), "peak_rss_max_bytes": max(memory),
                "joblib_read_bytes": sum(row["second_metrics"]["store"]["bytes_read"] for row in selected)
                    if method == "joblib_memory" else None,
                "joblib_written_bytes": sum(row["first_metrics"]["store"]["bytes_written"] for row in selected)
                    if method == "joblib_memory" else None,
            }
    report = {"runs": rows, "summary": summary,
              "protocol": "Fresh process per repetition; two executions per method; three repetitions; no timing comparison"}
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"runs": len(rows), "failed": sum(row["status"] != "completed" for row in rows),
                      "summary": summary}, indent=2))
    return 0 if all(row["status"] == "completed" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
