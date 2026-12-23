from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental import (  # noqa: E402
    ArtifactStore,
    IncrementalEngine,
    audit_provenance,
    compare_runs,
    full_rerun,
)
from tcad_incremental.serialization import artifact_equal, dump_artifact  # noqa: E402
from tcad_incremental.workflows.stim_memory import (  # noqa: E402
    DEFAULT_CONFIGURATION,
    make_stim_memory_graph,
    required_configuration_reads,
)

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
PROTOCOL = RESEARCH / "protocol-v3.md"
DEFAULT_OUT = RESEARCH / "results/phase1-v3"


def environment_record() -> dict:
    packages = {name: importlib.metadata.version(name)
                for name in ("numpy", "stim", "pymatching", "pytest")}
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }


def environment_id(environment: dict) -> str:
    package_text = ",".join(f"{name}={version}" for name, version in environment["packages"].items())
    return f"python={platform.python_version()};{package_text};platform={platform.system()}"


def source_records() -> list[dict]:
    files = set((SRC / "tcad_incremental").rglob("*.py"))
    files.update(HERE.glob("*.py"))
    files.add(RESEARCH / "scripts" / "verify_phase1_v3.py")
    files.add(RESEARCH / "scripts" / "verify_artifact_identity.py")
    records = []
    for path in sorted(files):
        records.append({
            "path": path.relative_to(PROJECT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return records


def logical_summary(result) -> dict:
    summary = result.artifacts["logical_failure"]
    return {
        "errors": summary["errors"],
        "shots": summary["shots"],
        "logical_failure_rate": summary["logical_failure_rate"],
        "wilson95_low": summary["wilson95_low"],
        "wilson95_high": summary["wilson95_high"],
    }


def circuit_noise_record(result) -> dict:
    probability = next(
        instruction.gate_args_copy()[0]
        for instruction in result.artifacts["circuit"].flattened()
        if instruction.name == "DEPOLARIZE2")
    return {"value": probability, "hex": probability.hex()}


def save_raw_pair(output: Path, campaign: str, step: int, candidate, reference) -> tuple[str, dict]:
    relative = Path("raw") / campaign / f"step-{step:02d}"
    target = output / relative
    target.mkdir(parents=True, exist_ok=False)
    array_path = target / "arrays.npz"
    np.savez_compressed(
        array_path,
        incremental_detectors=candidate.artifacts["samples"]["detectors"],
        incremental_observables=candidate.artifacts["samples"]["observables"],
        incremental_predictions=candidate.artifacts["predictions"],
        incremental_failures=candidate.artifacts["logical_failure"]["failures"],
        reference_detectors=reference.artifacts["samples"]["detectors"],
        reference_observables=reference.artifacts["samples"]["observables"],
        reference_predictions=reference.artifacts["predictions"],
        reference_failures=reference.artifacts["logical_failure"]["failures"],
    )
    artifact_files = {}
    for node in ("circuit", "dem"):
        incremental_path = target / f"incremental-{node}.artifact"
        reference_path = target / f"reference-{node}.artifact"
        incremental_display = target / f"incremental-{node}.txt"
        reference_display = target / f"reference-{node}.txt"
        incremental_path.write_bytes(dump_artifact(candidate.artifacts[node]))
        reference_path.write_bytes(dump_artifact(reference.artifacts[node]))
        incremental_display.write_text(str(candidate.artifacts[node]), encoding="utf-8")
        reference_display.write_text(str(reference.artifacts[node]), encoding="utf-8")
        artifact_files[node] = {
            "incremental": incremental_path.relative_to(output).as_posix(),
            "reference": reference_path.relative_to(output).as_posix(),
            "incremental_display": incremental_display.relative_to(output).as_posix(),
            "reference_display": reference_display.relative_to(output).as_posix(),
        }
    return array_path.relative_to(output).as_posix(), artifact_files


def transition_metrics(candidate, reference, previous_reference) -> dict:
    missed_invalidation = []
    over_invalidation = []
    stale_reuse = []
    for name in reference.artifacts:
        matches_reference = artifact_equal(candidate.artifacts[name], reference.artifacts[name])
        reused = candidate.nodes[name]["status"] == "reused"
        if reused and not matches_reference:
            missed_invalidation.append(name)
            stale_reuse.append(name)
        if previous_reference is not None:
            unchanged = artifact_equal(previous_reference.artifacts[name], reference.artifacts[name])
            if unchanged and not reused:
                over_invalidation.append(name)
    return {
        "missed_invalidation_nodes": missed_invalidation,
        "missed_invalidation_count": len(missed_invalidation),
        "over_invalidation_nodes": over_invalidation,
        "over_invalidation_count": len(over_invalidation),
        "stale_reuse_nodes": stale_reuse,
        "stale_reuse_count": len(stale_reuse),
        "previous_circuit_display_equal": (
            None if previous_reference is None else
            str(previous_reference.artifacts["circuit"]) == str(reference.artifacts["circuit"])),
        "previous_circuit_exact_equal": (
            None if previous_reference is None else
            artifact_equal(previous_reference.artifacts["circuit"], reference.artifacts["circuit"])),
    }


def campaign_totals(steps: list[dict], side: str) -> dict:
    runs = [step[f"{side}_run"] for step in steps]
    stages = {}
    for stage in ("audit", "validation", "lookup", "execution", "storage"):
        stages[stage] = {
            unit: sum(run["metrics"]["stages"][stage][unit] for run in runs)
            for unit in ("wall_s", "cpu_s")
        }
    return {
        "runs": len(runs),
        "total_wall_s": sum(run["metrics"]["total_wall_s"] for run in runs),
        "total_cpu_s": sum(run["metrics"]["total_cpu_s"] for run in runs),
        "stages": stages,
        "reused_nodes": sum(run["metrics"]["reused_nodes"] for run in runs),
        "built_nodes": sum(run["metrics"]["built_nodes"] for run in runs),
        "forced_rebuild_nodes": sum(run["metrics"]["forced_rebuild_nodes"] for run in runs),
        "run_isolated_nodes": sum(run["metrics"]["run_isolated_nodes"] for run in runs),
        "cache_bytes_read": sum(run["metrics"]["store"]["bytes_read"] for run in runs),
        "cache_bytes_written": sum(run["metrics"]["store"]["bytes_written"] for run in runs),
        "final_cache_footprint_bytes": runs[-1]["metrics"]["store"]["footprint_bytes"],
    }


def classify_provenance(provenance: dict, comparison: dict) -> dict:
    for row in provenance["mismatches"]:
        content_equal = comparison["artifact_equality"][row["node"]]
        row["artifact_equal_to_reference"] = content_equal
        if row["status"] == "reused":
            row["classification"] = "equivalent_content_reuse" if content_equal else "stale_content_reuse"
        else:
            row["classification"] = "rebuilt_current_content" if content_equal else "inconsistent_rebuild"
    provenance["equivalent_content_reuse_count"] = sum(
        row["classification"] == "equivalent_content_reuse" for row in provenance["mismatches"])
    provenance["stale_content_reuse_count"] = sum(
        row["classification"] == "stale_content_reuse" for row in provenance["mismatches"])
    return provenance


def execute_campaign(output: Path, label: str, declaration: str,
                     configurations: list[dict], env_id: str) -> dict:
    candidate_graph = make_stim_memory_graph(declaration)
    reference_graph = make_stim_memory_graph("complete")
    engine = IncrementalEngine(
        candidate_graph, ArtifactStore(output / "stores" / label / "incremental"), env_id)
    steps = []
    references = []
    for index, configuration in enumerate(configurations):
        candidate = engine.execute(configuration)
        reference = full_rerun(
            reference_graph, configuration,
            output / "stores" / label / "references" / f"step-{index:02d}", env_id)
        comparison = compare_runs(reference, candidate)
        provenance = classify_provenance(
            audit_provenance(candidate, required_configuration_reads()), comparison)
        array_file, artifact_files = save_raw_pair(output, label, index, candidate, reference)
        previous_reference = references[-1] if references else None
        step = {
            "step": index,
            "configuration": configuration,
            "declaration": declaration,
            "incremental_run": candidate.to_record(),
            "reference_run": reference.to_record(),
            "comparison": comparison,
            "provenance_audit": provenance,
            "transition": transition_metrics(candidate, reference, previous_reference),
            "incremental_logical_failure": logical_summary(candidate),
            "reference_logical_failure": logical_summary(reference),
            "incremental_circuit_noise": circuit_noise_record(candidate),
            "reference_circuit_noise": circuit_noise_record(reference),
            "array_file": array_file,
            "artifact_files": artifact_files,
        }
        steps.append(step)
        references.append(reference)
    incremental_totals = campaign_totals(steps, "incremental")
    reference_totals = campaign_totals(steps, "reference")
    return {
        "label": label,
        "declaration": declaration,
        "evidence": candidate_graph.evidence_report(),
        "steps": steps,
        "incremental_totals": incremental_totals,
        "reference_totals": reference_totals,
        "incremental_to_reference_wall_ratio": (
            incremental_totals["total_wall_s"] / reference_totals["total_wall_s"]),
        "inconsistent_runs": sum(step["comparison"]["inconsistent_run"] for step in steps),
        "provenance_mismatches": sum(step["provenance_audit"]["mismatch_count"] for step in steps),
        "equivalent_content_configuration_differences": sum(
            step["provenance_audit"]["equivalent_content_reuse_count"] for step in steps),
        "stale_reuses": sum(step["transition"]["stale_reuse_count"] for step in steps),
        "missed_invalidations": sum(step["transition"]["missed_invalidation_count"] for step in steps),
        "over_invalidations": sum(step["transition"]["over_invalidation_count"] for step in steps),
    }


def run_experiment(output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing experiment directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    environment = environment_record()
    env_id = environment_id(environment)

    def config(**changes):
        value = dict(DEFAULT_CONFIGURATION)
        value.update(changes)
        return value

    base = config()
    high_noise = config(physical_error_rate=0.05)
    more_shots = config(physical_error_rate=0.05, shots=512)
    new_seed = config(physical_error_rate=0.05, shots=512, sampler_seed=11)
    precise = config(physical_error_rate=0.0123456789)
    precise_more = config(physical_error_rate=0.0123456789, shots=512)
    precise_close = config(physical_error_rate=0.01234567892, shots=512)
    campaigns = {
        "complete": execute_campaign(
            output, "complete", "complete",
            [base, base, high_noise, more_shots, new_seed, base], env_id),
        "missing_noise": execute_campaign(
            output, "missing_noise", "missing_noise", [base, high_noise], env_id),
        "unresolved": execute_campaign(
            output, "unresolved", "unresolved", [base, base], env_id),
        "precision": execute_campaign(
            output, "precision", "complete",
            [precise, precise_more, precise_close, precise], env_id),
        "unresolved_hidden": execute_campaign(
            output, "unresolved_hidden", "unresolved_missing_noise",
            [base, high_noise, high_noise, base], env_id),
    }
    report = {
        "metadata": {
            "created_at": datetime.now().astimezone().isoformat(),
            "experiment": "TCAD Phase 1 native-identity and conservative-representation verification sequence",
            "protocol": PROTOCOL.relative_to(PROJECT).as_posix(),
            "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "environment": environment,
            "environment_id": env_id,
            "source_files": source_records(),
            "statistical_unit": {
                "correctness": "configuration transition",
                "timing": "complete campaign",
                "scientific_output": "paired shot within a configuration",
            },
            "scope": "Development-set functional verification; no cross-workload performance inference",
        },
        "campaigns": campaigns,
        "acceptance": {
            "complete_all_artifacts_match": campaigns["complete"]["inconsistent_runs"] == 0,
            "complete_no_provenance_mismatch": campaigns["complete"]["provenance_mismatches"] == 0,
            "missing_noise_stale_reuse_observed": campaigns["missing_noise"]["stale_reuses"] > 0,
            "missing_noise_provenance_detected": campaigns["missing_noise"]["provenance_mismatches"] > 0,
            "unresolved_second_run_fully_forced": (
                campaigns["unresolved"]["steps"][1]["incremental_run"]["metrics"]["forced_rebuild_nodes"] == 5),
            "sampling_increase_reused_deterministic_nodes": all(
                campaigns["complete"]["steps"][3]["incremental_run"]["nodes"][name]["status"] == "reused"
                for name in ("circuit", "dem")),
            "historical_revisit_matched_full_rerun": (
                not campaigns["complete"]["steps"][5]["comparison"]["inconsistent_run"]
                and campaigns["complete"]["steps"][5]["incremental_run"]["metrics"]["reused_nodes"] == 5),
            "precision_all_artifacts_match": campaigns["precision"]["inconsistent_runs"] == 0,
            "precision_configuration_differences_have_equal_content": (
                campaigns["precision"]["equivalent_content_configuration_differences"] >= 1
                and campaigns["precision"]["stale_reuses"] == 0),
            "precision_sampling_reuses_lossless_deterministic_artifacts": all(
                campaigns["precision"]["steps"][1]["incremental_run"]["nodes"][name]["status"] == "reused"
                for name in ("circuit", "dem")),
            "display_equal_probabilities_remain_distinct": (
                campaigns["precision"]["steps"][2]["transition"]["previous_circuit_display_equal"] is True
                and campaigns["precision"]["steps"][2]["transition"]["previous_circuit_exact_equal"] is False),
            "precision_historical_revisit_matches": (
                not campaigns["precision"]["steps"][3]["comparison"]["inconsistent_run"]
                and campaigns["precision"]["steps"][3]["incremental_run"]["metrics"]["reused_nodes"] == 5),
            "unresolved_hidden_all_runs_complete_and_match": all(
                not step["comparison"]["inconsistent_run"]
                and step["incremental_run"]["metrics"]["forced_rebuild_nodes"] == 5
                and step["incremental_run"]["metrics"]["run_isolated_nodes"] == 5
                for step in campaigns["unresolved_hidden"]["steps"]),
            "unresolved_hidden_uses_distinct_run_storage": len({
                step["incremental_run"]["metrics"]["run_id"]
                for step in campaigns["unresolved_hidden"]["steps"]
            }) == len(campaigns["unresolved_hidden"]["steps"]),
        },
    }
    report_path = output / "phase1-results.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report = run_experiment(args.out.resolve())
    print(json.dumps({
        "output": str(args.out.resolve()),
        "acceptance": report["acceptance"],
        "campaigns": {
            name: {
                "inconsistent_runs": campaign["inconsistent_runs"],
                "stale_reuses": campaign["stale_reuses"],
                "provenance_mismatches": campaign["provenance_mismatches"],
                "wall_time_ratio": campaign["incremental_to_reference_wall_ratio"],
            } for name, campaign in report["campaigns"].items()
        },
    }, indent=2))
    return 0 if all(report["acceptance"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
