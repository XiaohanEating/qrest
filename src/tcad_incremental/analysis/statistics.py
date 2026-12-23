from __future__ import annotations

import math
import random

import numpy as np


def paired_rows(rows: list[dict], method: str, baseline: str) -> list[dict]:
    selected = [row for row in rows if row.get("status") == "completed"
                and row.get("method") in {method, baseline}]
    grouped = {}
    for row in selected:
        grouped.setdefault((row["order"], row.get("job_id", row["design_id"])), {})[row["method"]] = row
    pairs = []
    for (order, job_id), methods in grouped.items():
        if method not in methods or baseline not in methods:
            continue
        candidate = methods[method]
        reference = methods[baseline]
        candidate_time = candidate["metrics"]["total_wall_s"]
        reference_time = reference["metrics"]["total_wall_s"]
        pairs.append({
            "order": order, "job_id": job_id, "design_id": candidate["design_id"], "project": candidate["project"],
            "split": candidate["split"], "configuration": candidate["configuration"],
            "candidate_time": candidate_time, "reference_time": reference_time,
            "difference": candidate_time - reference_time,
            "log_ratio": math.log(candidate_time / reference_time),
        })
    return pairs


def describe_pairs(pairs: list[dict]) -> dict:
    if not pairs:
        return {"pairs": 0}
    log_ratios = np.array([row["log_ratio"] for row in pairs], dtype=float)
    ratios = np.exp(log_ratios)
    differences = np.array([row["difference"] for row in pairs], dtype=float)
    return {
        "pairs": len(pairs),
        "geometric_mean_ratio": float(np.exp(log_ratios.mean())),
        "median_ratio": float(np.median(ratios)),
        "ratio_q10": float(np.quantile(ratios, 0.1)),
        "ratio_q90": float(np.quantile(ratios, 0.9)),
        "median_difference_s": float(np.median(differences)),
        "wins": int(np.sum(log_ratios < 0)),
        "ties": int(np.sum(log_ratios == 0)),
        "losses": int(np.sum(log_ratios > 0)),
        "candidate_total_s": float(sum(row["candidate_time"] for row in pairs)),
        "reference_total_s": float(sum(row["reference_time"] for row in pairs)),
    }


def cluster_bootstrap(values: list[dict], cluster_key: str, estimator, repetitions: int = 2000,
                      seed: int = 20261220) -> dict:
    if not values:
        return {"repetitions": 0}
    clusters = {}
    for value in values:
        clusters.setdefault(value[cluster_key], []).append(value)
    names = sorted(clusters)
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sampled = [rng.choice(names) for _ in names]
        rows = [row for name in sampled for row in clusters[name]]
        estimates.append(float(estimator(rows)))
    point = float(estimator(values))
    return {
        "point": point, "clusters": len(names), "repetitions": repetitions,
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "seed": seed,
    }


def geometric_mean_estimator(rows: list[dict]) -> float:
    return float(np.exp(np.mean([row["log_ratio"] for row in rows])))


def ols_design_matrix(pairs: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = ["intercept", "project_quits", "log_shots", "log_noise", "rounds",
             "decoder_bposd", "order_revisit", "quits_x_log_shots"]
    x = []
    y = []
    for row in pairs:
        configuration = row["configuration"]
        project_quits = float(row["project"] == "Quits")
        shots = configuration["shots"]
        noise = (configuration.get("physical_error_rate")
                 or (0.001 if configuration.get("noise") == "SD6" else 0.0002))
        log_shots = math.log(shots)
        x.append([
            1.0, project_quits, log_shots, math.log(noise), configuration["rounds"],
            float(configuration.get("decoder", "PyMatching") == "BP-OSD"),
            float(row["order"] == "revisit"), project_quits * log_shots,
        ])
        y.append(row["log_ratio"])
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), names


def ols_coefficients(rows: list[dict]) -> list[float]:
    x, y, _ = ols_design_matrix(rows)
    coefficients, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return coefficients.tolist()


def pareto_front(rows: list[dict]) -> list[dict]:
    front = []
    for row in rows:
        dominated = any(
            other["risk"] <= row["risk"] and other["cost"] <= row["cost"]
            and other["setup"] <= row["setup"]
            and (other["risk"] < row["risk"] or other["cost"] < row["cost"]
                 or other["setup"] < row["setup"])
            for other in rows)
        if not dominated:
            front.append(row)
    return front
