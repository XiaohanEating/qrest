from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = PROJECT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcad_incremental.baselines import DirectNativeExecutor
from tcad_incremental.baselines.dynamic import AccessTrackingDict, _global_reads
from tcad_incremental.design import build_design
from tcad_incremental.serialization import artifact_digest
from tcad_incremental.workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION, make_quits_memory_graph
from tcad_incremental.workflows.stim_memory import DEFAULT_CONFIGURATION, make_stim_memory_graph

RESEARCH = PROJECT / "research/tcad-incremental-2026-12-20"
OUT = RESEARCH / "results/phase3"


def source_records():
    files = set((SRC / "tcad_incremental").rglob("*.py"))
    files.update(HERE.glob("*.py"))
    files.add(RESEARCH / "scripts" / "verify_phase3.py")
    return [{"path": path.relative_to(PROJECT).as_posix(),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(files)]


def precheck():
    records = []
    cases = []
    for distance in (3, 5):
        for rounds in (2, 3, 5):
            cases.append(("Stim", f"d{distance}-r{rounds}", make_stim_memory_graph(),
                          dict(DEFAULT_CONFIGURATION, distance=distance, rounds=rounds, shots=4)))
    for code in ("BB", "HGP", "QLP"):
        decoders = ("BP-OSD",) if code == "BB" else ("PyMatching", "BP-OSD")
        extractors = ("zxcoloration", "custom") if code == "BB" else ("zxcoloration", "cardinal")
        for extractor in extractors:
            for decoder in decoders:
                configuration = dict(DEFAULT_QUITS_CONFIGURATION,
                                     code=code, extractor=extractor, decoder=decoder,
                                     decompose_errors=decoder == "PyMatching", shots=4)
                cases.append(("Quits", f"{code}-{extractor}-{decoder}", make_quits_memory_graph(), configuration))
    for project, label, graph, configuration in cases:
        start = time.perf_counter()
        try:
            result = DirectNativeExecutor(graph, "phase3-precheck").execute(configuration)
            records.append({"project": project, "case": label, "status": "passed",
                            "wall_s": time.perf_counter() - start,
                            "shots": result.artifacts["logical_failure"]["shots"]})
        except Exception as exc:
            records.append({"project": project, "case": label, "status": "failed",
                            "wall_s": time.perf_counter() - start,
                            "error": f"{type(exc).__name__}: {exc}"})
    return records


def manual_ground_truth():
    rows = []
    mappings = {
        "Stim": {
            "circuit": ("distance", "rounds", "physical_error_rate"),
            "dem": ("decompose_errors",), "samples": ("shots", "sampler_seed"),
            "predictions": (),
        },
        "Quits": {
            "code": ("code",), "circuit": ("code", "extractor", "noise", "rounds"),
            "dem": ("decompose_errors",), "samples": ("shots", "sampler_seed"),
            "predictions": ("decoder", "decoder_seed"),
        },
    }
    for project, producers in mappings.items():
        for producer, coordinates in producers.items():
            for coordinate in coordinates:
                evidence = f"src/tcad_incremental/workflows/{project.lower()}_memory.py::{producer}"
                if project == "Quits" and producer == "circuit":
                    evidence += "; third_party/quits-0f36b8c5a9b81d6b7be0cef2c81c61b5850c0452/src/quits/qldpc_code/base.py:115-119"
                rows.append({
                    "project": project, "producer": producer, "coordinate": coordinate,
                    "dependency_type": "Read Dependency", "source_evidence": evidence,
                    "independence": "Analyst interface review before runtime labels",
                })
    return {"label_type": "G1 manual Read Dependency", "rows": rows}


def runtime_trace(graph, configuration):
    artifacts = {}
    rows = []
    for name in graph.topological_order:
        producer = graph.producers[name]
        tracked_configuration = AccessTrackingDict(configuration)
        tracked_inputs = AccessTrackingDict({p: artifacts[p] for p in producer.predecessors})
        value = producer.produce(tracked_configuration, tracked_inputs)
        artifacts[name] = value
        rows.append({
            "producer": name, "configuration_reads": sorted(tracked_configuration.accesses),
            "predecessor_reads": sorted(tracked_inputs.accesses),
            "global_snapshots": sorted(_global_reads(producer.produce)),
        })
    return rows


def perturbations(project: str, configuration: dict):
    if project == "Stim":
        changes = {
            "distance": 5 if configuration["distance"] == 3 else 3,
            "rounds": configuration["rounds"] + 1,
            "physical_error_rate": 0.01,
            "decompose_errors": not configuration["decompose_errors"],
            "shots": configuration["shots"] * 2,
            "sampler_seed": configuration["sampler_seed"] + 1,
        }
    else:
        changes = {
            "code": {"BB": "HGP", "HGP": "QLP", "QLP": "HGP"}[configuration["code"]],
            "extractor": "custom" if configuration["extractor"] == "zxcoloration" and configuration["code"] == "BB"
                else "cardinal" if configuration["extractor"] == "zxcoloration" else "zxcoloration",
            "noise": "SI1000" if configuration["noise"] == "SD6" else "SD6",
            "rounds": configuration["rounds"] + 1,
            "decoder": "BP-OSD" if configuration["decoder"] == "PyMatching" else "PyMatching",
            "decoder_seed": configuration["decoder_seed"] + 1,
            "shots": configuration["shots"] * 2,
            "sampler_seed": configuration["sampler_seed"] + 1,
        }
    for coordinate, value in changes.items():
        variant = dict(configuration)
        variant[coordinate] = value
        yield coordinate, variant


def functional_ground_truth(anchors):
    rows = []
    for anchor in anchors:
        project = anchor["project"]
        graph = make_stim_memory_graph() if project == "Stim" else make_quits_memory_graph()
        configuration = anchor["configuration"]
        base = DirectNativeExecutor(graph, "phase3-g3").execute(configuration)
        base_digests = {name: artifact_digest(value) for name, value in base.artifacts.items()}
        for coordinate, variant in perturbations(project, configuration):
            if project == "Quits" and configuration["code"] == "BB" and coordinate == "decoder":
                rows.append({
                    "project": project, "anchor": anchor["name"], "coordinate": coordinate,
                    "variant_configuration": variant, "status": "not_applicable_single_level_domain",
                    "reason": "The frozen BB legal domain contains BP-OSD only; PyMatching is incompatible with its DEM",
                })
                continue
            try:
                result = DirectNativeExecutor(graph, "phase3-g3").execute(variant)
                digests = {name: artifact_digest(value) for name, value in result.artifacts.items()}
                changed = [name for name in digests if digests[name] != base_digests[name]]
                rows.append({
                    "project": project, "anchor": anchor["name"], "coordinate": coordinate,
                    "variant_configuration": variant, "status": "executed",
                    "changed_nodes": changed,
                    "unchanged_nodes": [name for name in digests if name not in changed],
                    "base_digests": base_digests, "variant_digests": digests,
                    "label_type": "Observed Functional Dependency in the executed perturbation domain",
                })
            except Exception as exc:
                rows.append({
                    "project": project, "anchor": anchor["name"], "coordinate": coordinate,
                    "variant_configuration": variant, "status": "execution_failure",
                    "error": f"{type(exc).__name__}: {exc}",
                })
    return rows


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    design = build_design()
    checks = precheck()
    anchors = [
        {"name": "stim-base", "project": "Stim", "split": "development",
         "configuration": dict(DEFAULT_CONFIGURATION, shots=16)},
        {"name": "quits-bb", "project": "Quits", "split": "development",
         "configuration": dict(DEFAULT_QUITS_CONFIGURATION, decoder="BP-OSD",
                               decompose_errors=False, shots=8)},
        {"name": "quits-hgp", "project": "Quits", "split": "development",
         "configuration": dict(DEFAULT_QUITS_CONFIGURATION, code="HGP", shots=8)},
        {"name": "quits-qlp", "project": "Quits", "split": "holdout",
         "configuration": dict(DEFAULT_QUITS_CONFIGURATION, code="QLP", shots=8)},
    ]
    g2 = []
    for anchor in anchors:
        graph = make_stim_memory_graph() if anchor["project"] == "Stim" else make_quits_memory_graph()
        g2.append({"name": anchor["name"], "project": anchor["project"], "split": anchor["split"],
                   "configuration": anchor["configuration"],
                   "rows": runtime_trace(graph, anchor["configuration"])})
    g3 = functional_ground_truth(anchors)
    report = {
        "metadata": {
            "protocol": "research/tcad-incremental-2026-12-20/phase3-protocol.md",
            "protocol_sha256": hashlib.sha256((RESEARCH / "phase3-protocol.md").read_bytes()).hexdigest(),
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "packages": {name: importlib.metadata.version(name)
                                         for name in ("numpy", "scipy", "stim", "pymatching", "quits")}},
            "source_files": source_records(),
            "split_rule": "Stim distance 5 and Quits QLP held out by physical structure",
        },
        "design": design, "precheck": checks,
        "ground_truth": {
            "g1": manual_ground_truth(), "g2": g2, "g3": g3,
            "labels_kept_separate": True,
        },
        "acceptance": {
            "all_structural_prechecks_passed": all(row["status"] == "passed" for row in checks),
            "unique_design_ids": len({row["id"] for row in design["designs"]}) == len(design["designs"]),
            "orders_cover_same_designs": all(set(order) == set(design["orders"]["original"])
                                               for name, order in design["orders"].items() if name != "revisit"),
            "g3_all_legal_perturbations_executed": all(
                row["status"] in {"executed", "not_applicable_single_level_domain"} for row in g3),
            "development_and_holdout_present": design["counts"]["development"] > 0
                and design["counts"]["holdout"] > 0,
        },
    }
    (OUT / "phase3-results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "workload-manifest.json").write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "counts": design["counts"], "acceptance": report["acceptance"],
                      "precheck": checks, "g3_rows": len(g3)}, indent=2))
    return 0 if all(report["acceptance"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
