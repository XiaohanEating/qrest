# QReST

QReST identifies computations that different quantum error correction designs can share. A decoder comparison can use the same physical samples, while statistical refinement needs independent draws. QReST tracks dependencies, native artifact content and random task identities at each simulation stage.

## Verify the recorded experiments

From the repository root, run this command with Python 3.11 or newer. It uses the standard library and never launches a simulator.

```sh
python experiments/reproduce.py
```

It checks the release and frozen source hashes, reads all 288 paired runs and compares output digests across 35 surface-code runs. Download a clean checkout with the repository's line-ending settings. The frozen sources and measurements use byte-level checksums.

| Question | Evidence | Result on the recorded workload |
|---|---|---|
| How much work can be shared? | [48 plans](data/sharing/manifest.json) over four code families and six search patterns | With full retention, mean calls eliminated rise from 15.6% for whole tasks to 36.3% for stages. |
| How much time was saved? | [Paired runs](data/sharing/paired-records.json) across two storage media and three batches | Direct took 581.29 s and QReST took 421.92 s in total. The geometric mean time ratio was 0.845. |
| How does reuse scale? | [Surface-code runs](data/scalability/runs/) | The 10,000-request search used 22,550 of 60,000 calls with uncapped sample storage. |
| Are the scientific observations preserved? | [Suppression study](data/scalability/statistics.json) | All methods agreed on failure counts and digests for 15,728,640 labels from 5,242,880 physical shots. |

The [data index](data/README.md) explains the records, protocols, capacity limits and independent validation studies. The [core](src/tcad_incremental/) includes the stage partitioner, finite-plan executor, restricted analysis, codecs and simulation adapters.

## Recompute the statistics

Install NumPy and SciPy in a Python 3.11 environment to run the original statistical analysis, independently reconstruct the partitions, and check the intervals and sample lifetimes.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1
python experiments/reproduce.py --analyze
```

Analysis uses a temporary copy. It rebuilds the experiment directory layout expected by the archived drivers. The recorded times are measurements from a shared Windows host. Each large ordered surface-code condition has one run per method.

## Run simulations in a new directory

The reference interpreter was CPython 3.11.17. Set up the simulation environment from a clean checkout. The package versions are listed in the two experiment manifests. The QUITS adapter loads the source tree pinned under `third_party/`.

```sh
conda env create -f environment.yml
conda activate qrest
python -m pytest experiments/tcad -q
python experiments/reproduce.py --rerun ../qrest-fresh
```

Choose a new output directory outside the repository. Rerunning launches six workers for the finite plans, then isolated serial workers for the surface-code searches. It also regenerates the workflow grid and checks fault-model equivalence. The independent 960-request baseline summary remains a fixed input. Fresh measurements and their own manifests stay in the chosen directory. Timing depends on the host, and bitwise replay depends on the simulator version, architecture and random state.

## License and citation

The QReST code uses the [MIT license](LICENSE). Third-party source trees retain their upstream licenses. Use [CITATION.cff](CITATION.cff) to cite this software and record the commit used in your analysis.
