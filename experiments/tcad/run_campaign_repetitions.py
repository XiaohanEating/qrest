from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / "research/tcad-incremental-2026-12-20/results/campaign-repetitions"


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    for repetition in range(7):
        order = "AB" if repetition % 2 == 0 else "BA"
        work = OUT / str(repetition)
        command = [sys.executable, str(HERE / "campaign_worker.py"), "--order", order, "--work", str(work)]
        result = subprocess.run(command, cwd=PROJECT, env=environment,
                                capture_output=True, text=True, timeout=300)
        (work / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (work / "stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            rows.append({"status": "failed", "repetition": repetition, "order": order,
                         "exit_code": result.returncode})
        else:
            row = json.loads((work / "result.json").read_text(encoding="utf-8"))
            row.update(repetition=repetition, order=order)
            rows.append(row)
        print(f"campaign {repetition} {order}: {rows[-1]['status']}", flush=True)
    completed = [row for row in rows if row["status"] == "completed"]
    ratios = [row["ratio_ours_direct"] for row in completed]
    report = {
        "runs": rows, "repetitions": len(completed),
        "geometric_mean_ratio": float(np.exp(np.mean(np.log(ratios)))) if ratios else None,
        "median_ratio": float(np.median(ratios)) if ratios else None,
        "min_ratio": min(ratios) if ratios else None, "max_ratio": max(ratios) if ratios else None,
        "scope": "Seven fresh-process QLP holdout sequence pairs with AB/BA method-order rotation",
    }
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"repetitions": len(completed), "geometric_mean_ratio": report["geometric_mean_ratio"],
                      "range": [report["min_ratio"], report["max_ratio"]]}, indent=2))
    return 0 if len(completed) == 7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
