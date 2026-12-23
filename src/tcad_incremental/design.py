from __future__ import annotations

import hashlib
import itertools
import json
import random

import numpy as np
from scipy.stats import qmc

from .workflows.quits_memory import DEFAULT_QUITS_CONFIGURATION
from .workflows.stim_memory import DEFAULT_CONFIGURATION


def _record(project: str, source: str, split: str, configuration: dict, reason: str) -> dict:
    identity = hashlib.sha256(json.dumps(
        {"project": project, "configuration": configuration}, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "id": f"{project.lower()}-{identity}", "project": project, "source": source,
        "split": split, "configuration": configuration, "legal_reason": reason,
    }


def stim_designs() -> list[dict]:
    records = []
    for distance, rounds, probability, shots in itertools.product(
            (3, 5), (2, 3, 5), (0.0001, 0.001, 0.0123456789, 0.05), (256, 1024)):
        configuration = dict(DEFAULT_CONFIGURATION,
                             distance=distance, rounds=rounds,
                             physical_error_rate=probability, shots=shots)
        records.append(_record(
            "Stim", "constraint_factorial", "development" if distance == 3 else "holdout",
            configuration, "Stim rotated surface-code generator legal domain"))
    samples = qmc.Sobol(d=1, scramble=True, seed=20261220).random_base2(m=3)[:, 0]
    probabilities = np.exp(np.log(1e-4) + samples * (np.log(0.05) - np.log(1e-4)))
    for index, probability in enumerate(probabilities):
        distance = (3, 5)[index % 2]
        configuration = dict(DEFAULT_CONFIGURATION,
                             distance=distance, rounds=(2, 3, 5)[index % 3],
                             physical_error_rate=float(probability),
                             shots=(256, 1024)[index % 2])
        records.append(_record(
            "Stim", "sobol_log_physical_error_rate", "development" if distance == 3 else "holdout",
            configuration, "Space-filling continuous noise sample within Stim legal probability domain"))
    for distance, probability in itertools.product((3, 5), (0.001, 0.003, 0.01)):
        configuration = dict(DEFAULT_CONFIGURATION,
                             distance=distance, rounds=3, physical_error_rate=probability, shots=2000)
        records.append(_record(
            "Stim", "native_subject3", "development" if distance == 3 else "holdout",
            configuration, "Existing native Stim subject workload"))
    return records


def quits_designs() -> list[dict]:
    combinations = []
    for code in ("BB", "HGP", "QLP"):
        decoders = ("BP-OSD",) if code == "BB" else ("PyMatching", "BP-OSD")
        extractors = ("zxcoloration", "custom") if code == "BB" else ("zxcoloration", "cardinal")
        for extractor, decoder in itertools.product(extractors, decoders):
            combinations.append((code, extractor, decoder))
    records = []
    for (code, extractor, decoder), noise, rounds, shots in itertools.product(
            combinations, ("SD6", "SI1000"), (2, 3), (64, 256)):
        configuration = dict(DEFAULT_QUITS_CONFIGURATION,
                             code=code, extractor=extractor, decoder=decoder,
                             decompose_errors=decoder == "PyMatching", noise=noise,
                             rounds=rounds, shots=shots)
        records.append(_record(
            "Quits", "constraint_factorial", "holdout" if code == "QLP" else "development",
            configuration, "Quits code/extractor/decoder compatibility; BB uses nondecomposed BP-OSD DEM"))
    for code, decoder in (("BB", "BP-OSD"), ("HGP", "PyMatching"), ("QLP", "PyMatching")):
        configuration = dict(DEFAULT_QUITS_CONFIGURATION,
                             code=code, decoder=decoder,
                             decompose_errors=decoder == "PyMatching", shots=64)
        records.append(_record(
            "Quits", "native_quits", "holdout" if code == "QLP" else "development",
            configuration, "Native Quits memory-circuit construction"))
    return records


def execution_orders(records: list[dict]) -> dict[str, list[str]]:
    original = [record["id"] for record in records]
    randomized = list(original)
    random.Random(20261220).shuffle(randomized)
    by_id = {record["id"]: record for record in records}
    code = sorted(original, key=lambda identity: (
        by_id[identity]["project"], by_id[identity]["configuration"].get("code", "surface"),
        by_id[identity]["configuration"].get("distance", 0), identity))
    noise = sorted(original, key=lambda identity: (
        by_id[identity]["configuration"].get("noise", ""),
        by_id[identity]["configuration"].get("physical_error_rate", 0.0), identity))
    decoder = sorted(original, key=lambda identity: (
        by_id[identity]["configuration"].get("decoder", "PyMatching"), identity))
    revisit = original + [identity for index, identity in enumerate(original) if index % 4 == 0]
    return {
        "original": original, "random": randomized, "code_grouped": code,
        "noise_grouped": noise, "decoder_grouped": decoder, "revisit": revisit,
    }


def fault_declarations() -> list[dict]:
    faults = []
    specifications = {
        "Stim": {
            "circuit": ("distance", "rounds", "physical_error_rate"),
            "dem": ("decompose_errors",),
            "samples": ("shots", "sampler_seed"),
        },
        "Quits": {
            "code": ("code",),
            "circuit": ("code", "extractor", "noise", "rounds"),
            "dem": ("decompose_errors",),
            "samples": ("shots", "sampler_seed"),
            "predictions": ("decoder", "decoder_seed"),
        },
    }
    for project, producers in specifications.items():
        for producer, coordinates in producers.items():
            for coordinate in coordinates:
                faults.append({
                    "project": project, "producer": producer, "coordinates": [coordinate],
                    "fault_type": "missing_direct_dependency",
                    "split": "development" if producer in {"code", "circuit"} else "holdout",
                })
            for coordinates in itertools.combinations(coordinates, 2):
                faults.append({
                    "project": project, "producer": producer, "coordinates": list(coordinates),
                    "fault_type": "multiple_omissions", "split": "holdout",
                })
        for artifact in ("circuit", "dem"):
            faults.append({
                "project": project, "producer": artifact, "coordinates": [],
                "fault_type": f"stale_{artifact}", "split": "holdout",
            })
        faults.append({
            "project": project, "producer": "circuit", "coordinates": [],
            "fault_type": "version_mismatch", "split": "holdout",
        })
    return faults


def build_design() -> dict:
    merged = {}
    for record in stim_designs() + quits_designs():
        if record["id"] in merged:
            existing = merged[record["id"]]
            existing["source"] = "|".join(sorted(set(existing["source"].split("|") + [record["source"]])))
            if existing["split"] != record["split"]:
                raise ValueError(f"Conflicting split assignment for {record['id']}")
        else:
            merged[record["id"]] = record
    records = list(merged.values())
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate design identifier")
    return {
        "designs": records,
        "orders": execution_orders(records),
        "faults": fault_declarations(),
        "counts": {
            "designs": len(records),
            "development": sum(record["split"] == "development" for record in records),
            "holdout": sum(record["split"] == "holdout" for record in records),
            "stim": sum(record["project"] == "Stim" for record in records),
            "quits": sum(record["project"] == "Quits" for record in records),
            "faults": len(fault_declarations()),
        },
    }
