"""Compare CUDA-Q QEC native flat construction and reuse of a one-round CSS chunk."""
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter_ns
import json
import platform
import sys

import cudaq_qec as q
import numpy as np


def materialize(code, noise, rounds, dynamic):
    start = perf_counter_ns()
    if dynamic:
        chunk = q.extended_dem_from_css_matrices(code, noise)
        model = q.dem_close_all([chunk] * rounds)
    else:
        model = q.dem_from_css_matrices(code, noise, rounds)
    elapsed = perf_counter_ns() - start
    arrays = [np.asarray(getattr(model, attr)) for attr in
              ("detector_error_matrix", "observables_flips_matrix", "error_rates")]
    assert arrays[0].any() and arrays[1].any() and np.all(arrays[2] > 0)
    assert arrays[0].shape[1] == arrays[1].shape[1] == arrays[2].size
    return elapsed, arrays


def main():
    rows = []
    for distance, p in product((3, 5, 7), (.001, .01)):
        code = q.css_matrices_from_code(q.get_code("surface_code", distance=distance))
        noise = q.CssNoise()
        noise.px = noise.pz = p
        for rounds in (3, 5, 9):
            for rep in range(10):
                values = {}
                for mode in ([True, False] if rep % 2 else [False, True]):
                    values[mode] = materialize(code, noise, rounds, mode)
                flat, dynamic = values[False], values[True]
                equal = [np.array_equal(x, y) for x, y in zip(flat[1], dynamic[1])]
                rows.append(dict(distance=distance, p=p, rounds=rounds, repeat=rep,
                                 flat_ns=flat[0], dynamic_ns=dynamic[0], equal=equal,
                                 shape=[x.shape for x in flat[1]],
                                 hashes=[[sha256(x.tobytes()).hexdigest() for x in v[1]]
                                         for v in (flat, dynamic)]))
    report = dict(rows=rows, python=platform.python_version(), system=platform.platform(),
                  versions={k: version(k) for k in ("numpy","cudaq-qec-cu13","cuda-quantum-cu13")},
                  source=sha256(Path(__file__).read_bytes()).hexdigest())
    with open(sys.argv[1], "x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    assert all(all(row["equal"]) for row in rows)


if __name__ == "__main__":
    main()
