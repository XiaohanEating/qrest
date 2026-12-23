# QReST

Repository: https://github.com/XiaohanEating/qrest

QReST is a reliable incremental simulation framework for quantum error-correction (QEC) design-space exploration. It reuses valid intermediate circuits, detector error models, samples, and decoder outputs while checking dependency completeness, artifact identity, and stochastic-task identity. When a dependency cannot be resolved, QReST isolates the affected execution region and records provenance for reproducibility.

This release contains the QReST implementation, reproducible experiment drivers, machine-readable result data, and pinned third-party source trees. It deliberately excludes the manuscript, manuscript source, paper figures, figure-generation directories, and paper build products.

## Layout

- `src/tcad_incremental/` — QReST engine, dependency recovery, artifact serialization, storage, metrics, baselines, and workflows.
- `experiments/tcad/` — QEC experiment drivers and tests.
- `data/` — selected final JSON, CSV, and text outputs from the frozen experimental campaigns.
- `shared/` — small input fixtures required by selected experiments.
- `third_party/` — pinned measurement subjects and their licenses.
- `environment.yml` and `requirements-lock.txt` — dependency specifications.

## Installation

The reference environment uses Python 3.11.17. With conda, run `conda env create -f environment.yml` and then `conda activate qrest`. With an existing Python 3.11 environment, run `python -m pip install -r requirements-lock.txt`.

Set `PYTHONPATH` to the repository `src` directory when running directly from a checkout. On PowerShell, use `$env:PYTHONPATH = "$PWD\src"`.

## Verification

Run the core tests with `python -m pytest experiments/tcad -q`. The test suite exercises artifact identity, serialization, dependency recovery, workflow execution, and statistical summaries.

A representative controlled experiment can be launched with `python experiments/tcad/controlled/study.py --help`. Experiment outputs should be written to a new directory outside `data/` so that the published frozen results remain unchanged.

## Data

`data/README.md` documents each published result group and its generating campaign. The files are machine-readable snapshots. Their source hashes and the release file hash manifest are recorded in `data/MANIFEST.sha256`. SQLite caches and transient logs are excluded to keep the release focused on reusable scientific evidence.

## Reproducibility

Use the pinned Python and dependency versions, preserve the listed random seeds, and execute experiments in a clean output directory. Absolute paths and wall-clock measurements are machine-dependent. The result files record the protocol metadata needed to interpret each measurement.

## Third-party software

The QReST code is released under the MIT License in `LICENSE`. Third-party directories retain their upstream license files. QUITS is included as a pinned measurement subject. qecc_routing is included as a source subject for the dependency replay experiment.
