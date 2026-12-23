from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import sinter
import stim


def make_task(circuit: stim.Circuit, metadata: dict, decoder: str = "pymatching") -> sinter.Task:
    return sinter.Task(circuit=circuit, decoder=decoder, json_metadata=metadata)


def collect_native(tasks: list[sinter.Task], shots: int, resume_path: str | Path,
                   existing_paths: list[str | Path] | None = None) -> dict:
    resume_path = Path(resume_path)
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    stats = sinter.collect(
        num_workers=1,
        tasks=iter(tasks),
        max_shots=shots,
        save_resume_filepath=resume_path,
        existing_data_filepaths=existing_paths or (),
        print_progress=False,
        hint_num_tasks=len(tasks),
    )
    return {
        "wall_s": time.perf_counter() - wall_start,
        "cpu_s": time.process_time() - cpu_start,
        "resume_path": str(resume_path),
        "resume_bytes": resume_path.stat().st_size,
        "stats": [dataclasses.asdict(stat) for stat in stats],
        "native_interface": "sinter.Task + sinter.collect + existing_data_filepaths",
        "intermediate_artifact_reuse": "not exposed by this task-level interface",
        "seed_control": "CollectionOptions has no seed field in sinter 1.16.0",
    }
