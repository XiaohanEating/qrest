"""Large-sample paired comparison of direct execution and local cache formats."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import tempfile
import time

import joblib
import numpy as np
import pymatching
import stim
from joblib import Memory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tcad_incremental.serialization import dump_artifact
from tcad_incremental.store import ArtifactStore

OUT = ROOT / "research/tcad-incremental-2026-12-20/results/scale-storage/paired.json"
SEED = 20261220
SHOTS = (256, 4096, 16384)
DISTANCES = (3, 5)
REPEATS = 3


def compute(distance: int, shots: int) -> dict:
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=5,
        after_clifford_depolarization=0.003,
    )
    dem = circuit.detector_error_model(decompose_errors=True)
    det, obs = circuit.compile_detector_sampler(seed=SEED).sample(
        shots=shots, separate_observables=True
    )
    matching = pymatching.Matching.from_detector_error_model(dem)
    predictions = np.asarray([matching.decode(row) for row in det], dtype=np.uint8)
    failures = np.any(obs != predictions, axis=1).astype(np.uint8)
    def pack_array(value: np.ndarray) -> bytes:
        array = np.ascontiguousarray(value, dtype=np.uint8)
        return json.dumps({"shape": array.shape, "dtype": array.dtype.str}).encode() + b"\0" + array.tobytes()
    return {"circuit": dump_artifact(circuit), "dem": dump_artifact(dem),
            "detectors": pack_array(det), "observables": pack_array(obs),
            "predictions": pack_array(predictions), "failures": pack_array(failures),
            "error_count": int(failures.sum())}


def signature(result: dict) -> dict:
    return {key: hashlib.sha256(value if isinstance(value, bytes)
                                else str(value).encode()).hexdigest()
            for key, value in result.items()}


def direct_pair(distance: int, shots: int) -> tuple[dict, float]:
    start = time.perf_counter()
    a = compute(distance, shots)
    b = compute(distance, shots)
    return {"first": signature(a), "second": signature(b),
            "errors": [a["error_count"], b["error_count"]]}, time.perf_counter() - start


def cache_pair(method: str, distance: int, shots: int, cache_dir: Path) -> tuple[dict, float, int]:
    start = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"d{distance}-s{shots}-seed{SEED}"
    if method == "artifact_store":
        store = ArtifactStore(cache_dir)
        hit = store.load(key)
        if hit is None:
            first = compute(distance, shots)
            store.put(key, first, {"distance": distance, "shots": shots, "seed": SEED})
        else:
            first = hit.value
        second = store.load(key)
        record = {"first": signature(first), "second": signature(second.value),
                  "errors": [first["error_count"], second.value["error_count"]],
                  "hits": store.hits, "misses": store.misses,
                  "bytes_written": store.bytes_written, "bytes_read": store.bytes_read}
    elif method.startswith("joblib_compress_"):
        compression = int(method.rsplit("_", 1)[1])
        memory = Memory(cache_dir, verbose=0, compress=compression)
        cached = memory.cache(compute)
        a = cached(distance, shots)
        b = cached(distance, shots)
        record = {"first": signature(a), "second": signature(b),
                  "errors": [a["error_count"], b["error_count"]],
                  "bytes_on_disk": sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file())}
    else:
        raise ValueError(method)
    return record, time.perf_counter() - start, sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file())


def main() -> None:
    methods = ("direct", "artifact_store", "joblib_compress_0", "joblib_compress_3")
    pairs = []
    for distance in DISTANCES:
        for shots in SHOTS:
            for repeat in range(REPEATS):
                order = list(methods)
                random.Random(SEED + distance * 100 + shots + repeat).shuffle(order)
                values = {}
                for method in order:
                    if method == "direct":
                        values[method], elapsed = direct_pair(distance, shots)
                        values[method]["seconds"] = elapsed
                        values[method]["bytes_on_disk"] = 0
                    else:
                        with tempfile.TemporaryDirectory(prefix="tcad-scale-") as tmp:
                            rec, elapsed, size = cache_pair(method, distance, shots, Path(tmp) / "cache")
                        values[method] = {**rec, "seconds": elapsed, "bytes_on_disk": size}
                reference = values["direct"]["second"]
                for method in methods:
                    values[method]["matches_reference"] = (
                        values[method]["first"] == reference and values[method]["second"] == reference
                    )
                pairs.append({"distance": distance, "rounds": 5, "shots": shots,
                              "repeat": repeat, "order": order, "methods": values})
                print(distance, shots, repeat,
                      {m: round(values[m]["seconds"], 3) for m in methods}, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "stim": stim.__version__, "numpy": np.__version__,
                        "pymatching": pymatching.__version__, "joblib": joblib.__version__},
        "seed": SEED, "shots": SHOTS, "distances": DISTANCES, "repeats_per_cell": REPEATS,
        "unit": "one fresh-cache or direct sequence containing two identical requests",
        "pairs": pairs,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
