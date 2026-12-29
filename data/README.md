# Published data

## Finite plans and surface-code experiments

The [sharing](sharing/) directory contains 288 complete plan measurements across nine execution methods. Each of 48 plans runs on two storage media in three batches. Compare the per-method counters and direct reference digests in [runs](sharing/runs/) with the joined [paired records](sharing/paired-records.json). The [generated workflows](sharing/structure-grid.json) and [960-request study](matched-p0/summary.json) use separate protocols.

The [scalability](scalability/) directory contains [35 runs](scalability/runs/), including grouped and permuted surface-code searches and a logical error suppression study. Each ordered condition has one timing per method. The 8 MiB cap applies to retained sample arrays. The [count correction](scalability/notes.md) accompanies the unchanged frozen protocol. The suppression study evaluates 240 requests (five distances, four rates, four streams and three priors). The 80 physical batches are shared across the three priors.

Each row in a scale run records the failure count and the digests of the sample batch, predictions and failure vector. The [law checks](scalability/law.json) cover joint probabilities, seeded replay, decoder predictions and the use of actual predecessor values.

Run the [verification and analysis commands](../README.md) from the repository root. Original paths in the experiment manifests refer to the layout reconstructed by the runner. The release checksum file covers tracked files except itself.

## Additional controlled experiments

The data directory contains machine-readable outputs selected from the frozen QReST campaigns. No manuscript text, paper figure, or plotting source is included.

- `phase1-v3/` contains artifact identity and correctness validation outputs.
- `phase2/` contains dependency recovery and isolation outputs.
- `phase3/` contains workload and cost measurements.
- `phase4/` contains research-question results and verification metadata.
- `phase5/` contains ablations, correctness, grouped effects, cost breakdowns, and statistical summaries.
- `controlled-release/` and `controlled-final-verified/` contain frozen controlled-campaign manifests, summaries, checksums, and acceptance records.
- `matched-p0/` contains the four-strategy comparison and repair verification.
- `controlled-repair-close-loop-v2/` contains repair and replay measurements.
- `qecc-routing/` contains dependency-replay outputs for the independent QEC software subject.
- `scale-storage/` contains storage-lifecycle measurements.
- `cross-environment/` and `unified-environment/` contain environment metadata and cross-environment checks.

JSON and CSV fields are self-describing where possible. Campaign manifests record source hashes, environment versions, and seeds. Paths in metadata may refer to the original reference workstation and should be treated as provenance strings rather than portable paths.
