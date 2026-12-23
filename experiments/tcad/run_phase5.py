from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import sys
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental.analysis.statistics import (
    cluster_bootstrap,
    describe_pairs,
    geometric_mean_estimator,
    ols_coefficients,
    ols_design_matrix,
    paired_rows,
    pareto_front,
)

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/phase5"
METHODS = ("full_rerun_materialized", "whole_configuration", "joblib_memory",
           "declared_dag", "dynamic_trace", "ours")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def effect_row(name, pairs):
    description = describe_pairs(pairs)
    interval = cluster_bootstrap(pairs, "design_id", geometric_mean_estimator)
    return {"comparison": name, **description,
            "geometric_mean_ci95_low": interval.get("ci95_low"),
            "geometric_mean_ci95_high": interval.get("ci95_high"),
            "bootstrap_clusters": interval.get("clusters")}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in (RESEARCH / "results/phase4/records").rglob("*.json"):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    rq = json.loads((RESEARCH / "results/phase4/rq-results.json").read_text(encoding="utf-8"))
    effects = []
    for method in METHODS:
        pairs = paired_rows(rows, method, "direct_native")
        effects.append(effect_row(f"{method} vs Direct", pairs))
    for baseline in ("full_rerun_materialized", "declared_dag", "dynamic_trace", "whole_configuration"):
        pairs = paired_rows(rows, "ours", baseline)
        effects.append(effect_row(f"ours vs {baseline}", pairs))
    ours_pairs = paired_rows(rows, "ours", "direct_native")
    grouped_effects = []
    for project in ("Stim", "Quits"):
        for split in ("development", "holdout"):
            pairs = [row for row in ours_pairs if row["project"] == project and row["split"] == split]
            grouped_effects.append(effect_row(f"Ours vs Direct:{project}:{split}", pairs))
    for order in sorted({row["order"] for row in ours_pairs}):
        pairs = [row for row in ours_pairs if row["order"] == order]
        grouped_effects.append(effect_row(f"Ours vs Direct:order:{order}", pairs))
    _, _, coefficient_names = ols_design_matrix(ours_pairs)
    coefficients = ols_coefficients(ours_pairs)
    coefficient_rows = []
    for index, name in enumerate(coefficient_names):
        interval = cluster_bootstrap(
            ours_pairs, "design_id", lambda sample, i=index: ols_coefficients(sample)[i], repetitions=1000)
        coefficient_rows.append({"term": name, "estimate": coefficients[index],
                                 "ci95_low": interval["ci95_low"], "ci95_high": interval["ci95_high"]})
    correctness = []
    for method in ("direct_native", *METHODS):
        selected = [row for row in rows if row["method"] == method and row["status"] == "completed"]
        correctness.append({
            "method": method, "runs": len(selected),
            "inconsistent_runs": sum(row["comparison"]["inconsistent_run"] for row in selected),
            "scientific_mismatches": sum(not row["comparison"]["artifact_equality"]["logical_failure"]
                                         for row in selected),
            "total_wall_s": sum(row["metrics"]["total_wall_s"] for row in selected),
        })
    setup = {"direct_native": 0, "full_rerun_materialized": 0, "whole_configuration": 0,
             "joblib_memory": 1, "declared_dag": 16, "dynamic_trace": 0, "ours": 16}
    pareto_rows = [{"method": row["method"],
                    "risk": row["scientific_mismatches"] / row["runs"],
                    "cost": row["total_wall_s"], "setup": setup[row["method"]]}
                   for row in correctness]
    front = pareto_front(pareto_rows)
    report = {
        "rq1_dependency_visibility": rq["dependency_recovery"],
        "rq2_dependency_recovery": rq["dependency_recovery"],
        "rq3_correctness": correctness,
        "rq4_time_effects": effects,
        "rq5_multivariable": {"grouped_effects": grouped_effects, "ols_terms": coefficient_rows},
        "rq6_ablation": rq["ablation"],
        "pareto": {"rows": pareto_rows, "front": front},
        "faults": {"total": len(rq["faults"]),
                   "stale_provenance_detected": rq["stale_injection_provenance_detected"]},
        "protocol": {"paired_unit": "order x design", "bootstrap_cluster": "design_id",
                     "bootstrap_repetitions_effects": 2000, "bootstrap_repetitions_ols": 1000,
                     "composite_score": False},
    }
    (OUT / "statistical-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "table-method-effects.csv", effects)
    write_csv(OUT / "table-grouped-effects.csv", grouped_effects)
    write_csv(OUT / "table-ols-terms.csv", coefficient_rows)
    write_csv(OUT / "table-correctness.csv", correctness)
    write_csv(OUT / "table-dependency-recovery.csv", [
        {"group": name, **values} for name, values in rq["dependency_recovery"].items()])
    write_csv(OUT / "table-ablation.csv", [
        {"method": name, **values} for name, values in rq["ablation"].items()])
    write_csv(OUT / "table-pareto.csv", pareto_rows)
    print(json.dumps({"output": str(OUT), "method_effects": effects,
                      "correctness": correctness, "pareto_front": front}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
