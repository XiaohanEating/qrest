"""Matched cold-cache campaigns for recovery-module combinations."""
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

from study import (OUT, ENV, PROJECT, ObservedExecutor, anchor, base, digest,
                   execute, groups, read, train, write, artifact_digest, peak_rss_bytes)

VARIANTS = {
    "static_isolation": (True, False),
    "finite_isolation": (False, True),
    "joint_isolation": (True, True),
}


def worker(group, name):
    manifest = read(base.RESEARCH / "results/phase3/workload-manifest.json")
    configs = {d["id"]: d["configuration"] for d in manifest["designs"]}
    _, project, ids = next(g for g in groups() if g[0] == group)
    static, finite = VARIANTS[name]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as cache:
        started = perf_counter()
        ast, recovered, unresolved, timing = train(project, "explicit", static, finite)
        graph = base.execution_graph(anchor(project, "explicit"), static, finite,
                                     True, ast, recovered, unresolved)
        executor = ObservedExecutor(graph, cache, ENV)
        setup = perf_counter() - started
        rows = []
        for task_id in ids:
            actual, log = execute(executor, graph, configs[task_id])
            direct = base.DirectNativeExecutor(base.incomplete_graph(project), "reference")
            reference = direct.execute(configs[task_id])
            ref = {n: artifact_digest(v) for n, v in reference.artifacts.items()}
            rows.append(dict(id=task_id, **log, reference=ref))
        record = dict(group=group, variant=name, project=project, ids=ids,
                      setup_s=setup, **timing, rows=rows,
                      total_s=setup + sum(r["wall_s"] for r in rows),
                      peak_rss=peak_rss_bytes())
        write(out / f"{group}.json", record)
        print(name, group, len(rows), round(record["total_s"], 3), flush=True)


def main():
    out = OUT / "sequence-variants"
    out.mkdir(parents=True, exist_ok=True)
    order_offset = int(os.environ.get("TCAD_VARIANT_ORDER_OFFSET", "0"))
    if not (out / "manifest.json").exists():
        files = [Path(__file__).resolve(), Path(__file__).with_name("study.py"),
                 base.RESEARCH / "results/phase3/workload-manifest.json"]
        write(out / "manifest.json", dict(environment=ENV, python=sys.version,
             platform=platform.platform(), seed=os.environ["PYTHONHASHSEED"],
             order_offset=order_offset,
             sha256={p.relative_to(PROJECT).as_posix(): digest(p) for p in files}))
    seq = list(groups())
    for i, (group, _, _) in enumerate(seq):
        order = list(VARIANTS)
        shift = (i + order_offset) % len(order)
        order = order[shift:] + order[:shift]
        for name in order:
            target = OUT / "sequence-variants" / name / f"{group}.json"
            if not target.exists():
                subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                group, name], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
