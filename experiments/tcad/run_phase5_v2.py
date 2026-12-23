from __future__ import annotations

import json
from pathlib import Path

import run_phase5 as base
from tcad_incremental.analysis.statistics import pareto_front


def main() -> int:
    status = base.main()
    rows = []
    for path in (base.RESEARCH / "results/phase4/records").rglob("*.json"):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    methods = ("direct_native", *base.METHODS)
    setup = {"direct_native": 0, "full_rerun_materialized": 0, "whole_configuration": 0,
             "joblib_memory": 1, "declared_dag": 16, "dynamic_trace": 0, "ours": 16}
    original = []
    for method in methods:
        selected = [row for row in rows if row["method"] == method and row["order"] == "original"
                    and row["status"] == "completed"]
        original.append({
            "method": method, "runs": len(selected),
            "scientific_mismatches": sum(not row["comparison"]["artifact_equality"]["logical_failure"]
                                         for row in selected),
            "total_wall_s": sum(row["metrics"]["total_wall_s"] for row in selected),
        })
    pareto_rows = [{"method": row["method"],
                    "risk": row["scientific_mismatches"] / row["runs"],
                    "cost": row["total_wall_s"], "setup": setup[row["method"]]}
                   for row in original]
    report_path = base.OUT / "statistical-results.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["pareto"] = {
        "rows": pareto_rows, "front": pareto_front(pareto_rows),
        "scope": "Original order only; every method executes the same 142 designs",
    }
    report["rq3_correctness_original_order"] = original
    phase3 = json.loads((base.RESEARCH / "results/phase3/phase3-results.json").read_text(encoding="utf-8"))
    g3 = [row for row in phase3["ground_truth"]["g3"] if row["status"] == "executed"]
    coordinates = sorted({row["coordinate"] for row in g3})
    propagation = []
    for coordinate in coordinates:
        selected = [row for row in g3 if row["coordinate"] == coordinate]
        propagation.append({
            "coordinate": coordinate, "perturbations": len(selected),
            "mean_changed_nodes": sum(len(row["changed_nodes"]) for row in selected) / len(selected),
            "circuit_change_fraction": sum("circuit" in row["changed_nodes"] for row in selected) / len(selected),
            "final_output_change_fraction": sum("logical_failure" in row["changed_nodes"] for row in selected) / len(selected),
        })
    report["rq1_dependency_visibility"] = {
        "g1_read_labels": len(phase3["ground_truth"]["g1"]["rows"]),
        "g2_execution_anchors": len(phase3["ground_truth"]["g2"]),
        "g3_executed_perturbations": len(g3),
        "propagation": propagation,
    }
    base.write_csv(base.OUT / "table-rq1-propagation.csv", propagation)
    cost_rows = []
    node_rows = []
    for method in methods:
        selected = [row for row in rows if row["method"] == method and row["order"] == "original"
                    and row["status"] == "completed"]
        stages = {stage: sum(row["metrics"]["stages"][stage]["wall_s"] for row in selected)
                  for stage in ("audit", "validation", "lookup", "execution", "storage")}
        memory = [row["metrics"]["peak_rss_bytes"] for row in selected
                  if row["metrics"].get("peak_rss_bytes") is not None]
        cost_rows.append({
            "method": method, "runs": len(selected), **stages,
            "cpu_s": sum(row["metrics"]["total_cpu_s"] for row in selected),
            "cache_bytes_read": sum(row["metrics"]["store"]["bytes_read"] for row in selected),
            "cache_bytes_written": sum(row["metrics"]["store"]["bytes_written"] for row in selected),
            "max_cache_footprint_bytes": max(row["metrics"]["store"]["footprint_bytes"] for row in selected),
            "peak_rss_min_bytes": min(memory) if memory else None,
            "peak_rss_max_bytes": max(memory) if memory else None,
            "memory_comparison": "Process high-water range; not independent per-method measurements",
        })
        node_names = sorted({name for row in selected for name in row["nodes"]})
        for node in node_names:
            timing_available = any(node in row["nodes"] and "times" in row["nodes"][node]
                                   for row in selected)
            node_rows.append({
                "method": method, "node": node,
                "per_node_timing_available": timing_available,
                "execution_wall_s": sum(row["nodes"][node].get("times", {}).get("execution", {}).get("wall_s", 0.0)
                                        for row in selected if node in row["nodes"]) if timing_available else None,
                "executions": sum(row["nodes"][node]["status"] != "reused"
                                  for row in selected if node in row["nodes"]),
                "reuses": sum(row["nodes"][node]["status"] == "reused"
                              for row in selected if node in row["nodes"]),
            })
    report["rq4_cost_breakdown"] = cost_rows
    report["rq4_node_costs"] = node_rows
    base.write_csv(base.OUT / "table-cost-breakdown.csv", cost_rows)
    base.write_csv(base.OUT / "table-node-costs.csv", node_rows)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    base.write_csv(base.OUT / "table-pareto.csv", pareto_rows)
    base.write_csv(base.OUT / "table-correctness-original-order.csv", original)
    print(json.dumps({"pareto_scope": report["pareto"]["scope"],
                      "front": report["pareto"]["front"]}, indent=2))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
