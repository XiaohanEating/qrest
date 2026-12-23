from __future__ import annotations

import hashlib
import json
from pathlib import Path

import run_phase4


def main() -> int:
    metadata_path = run_phase4.OUT / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frozen_sources = metadata["source_files"]
    for source in frozen_sources:
        path = run_phase4.PROJECT / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Frozen source changed: {source['path']}")
    run_phase4.source_records = lambda: frozen_sources
    return run_phase4.main()


if __name__ == "__main__":
    raise SystemExit(main())
