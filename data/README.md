# Published data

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
