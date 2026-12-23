import math

from tcad_incremental.analysis.statistics import (
    cluster_bootstrap,
    describe_pairs,
    geometric_mean_estimator,
    ols_coefficients,
    ols_design_matrix,
    pareto_front,
)


def synthetic_rows():
    rows = []
    for index in range(12):
        configuration = {"shots": 64 * (1 + index % 3), "rounds": 2 + index % 3,
                         "physical_error_rate": 0.001 * (1 + index),
                         "decoder": "BP-OSD" if index % 2 else "PyMatching"}
        for method, ratio in (("direct_native", 1.0), ("ours", 0.5 + 0.01 * index)):
            rows.append({"status": "completed", "method": method, "order": "original",
                         "design_id": f"d{index}", "project": "Stim", "split": "development",
                         "configuration": configuration,
                         "metrics": {"total_wall_s": 10.0 * ratio}})
    return rows


def test_paired_effect_description_and_cluster_bootstrap():
    from tcad_incremental.analysis.statistics import paired_rows

    pairs = paired_rows(synthetic_rows(), "ours", "direct_native")
    description = describe_pairs(pairs)
    assert description["pairs"] == 12
    assert description["wins"] == 12
    assert description["geometric_mean_ratio"] < 1
    first = cluster_bootstrap(pairs, "design_id", geometric_mean_estimator, repetitions=100)
    second = cluster_bootstrap(pairs, "design_id", geometric_mean_estimator, repetitions=100)
    assert first == second
    assert first["clusters"] == 12


def test_ols_design_and_coefficients_are_finite():
    from tcad_incremental.analysis.statistics import paired_rows

    pairs = paired_rows(synthetic_rows(), "ours", "direct_native")
    x, y, names = ols_design_matrix(pairs)
    assert x.shape == (12, len(names))
    assert y.shape == (12,)
    assert all(math.isfinite(value) for value in ols_coefficients(pairs))


def test_pareto_front_removes_only_dominated_rows():
    rows = [
        {"method": "a", "risk": 0.0, "cost": 2.0, "setup": 1},
        {"method": "b", "risk": 0.1, "cost": 1.0, "setup": 0},
        {"method": "c", "risk": 0.2, "cost": 3.0, "setup": 2},
    ]
    front = pareto_front(rows)
    assert {row["method"] for row in front} == {"a", "b"}


def test_revisit_occurrences_pair_separately_but_cluster_by_physical_design():
    from tcad_incremental.analysis.statistics import paired_rows

    rows = []
    for occurrence in (0, 1):
        for method, wall in (("direct_native", 2.0), ("ours", 1.0)):
            rows.append({
                "status": "completed", "method": method, "order": "revisit",
                "design_id": "physical-a", "job_id": f"physical-a-occurrence-{occurrence:03d}",
                "project": "Stim", "split": "development",
                "configuration": {"shots": 64, "rounds": 2, "physical_error_rate": 0.001},
                "metrics": {"total_wall_s": wall},
            })
    pairs = paired_rows(rows, "ours", "direct_native")
    assert len(pairs) == 2
    assert {row["job_id"] for row in pairs} == {
        "physical-a-occurrence-000", "physical-a-occurrence-001"}
    interval = cluster_bootstrap(pairs, "design_id", geometric_mean_estimator, repetitions=20)
    assert interval["clusters"] == 1


def test_job_identifier_distinguishes_only_revisit_occurrences():
    from run_phase4 import job_identifier

    assert job_identifier("original", "a", 0) == "a"
    assert job_identifier("revisit", "a", 0) != job_identifier("revisit", "a", 1)
