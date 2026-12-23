"""Measure invalidate-and-recompute behavior after an observed-read alert."""
from pathlib import Path
import json
import os
import platform
import sys
import tempfile
from time import perf_counter

from study import (OUT, ENV, ObservedExecutor, anchor, base, digest, execute,
                   groups, read, train, write, artifact_digest)


def main():
    destination = OUT / "repair-replay.json"
    if destination.exists():
        raise FileExistsError(destination)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for project, organization, code, change in __import__("factorial").CASES:
        case = dict(project=project, organization=organization, code=code, change=change)
        case["base"], case["changed"] = base.configuration_for(case)
        ast, recovered, unresolved, training = train(project, organization, True, True)
        graph = base.execution_graph(anchor(project, organization), True, True,
                                     False, ast, recovered, unresolved)
        with tempfile.TemporaryDirectory(dir=OUT) as cache:
            engine = ObservedExecutor(graph, cache, ENV)
            first = engine.execute(base.enriched_configuration(graph, case["base"]))
            started = perf_counter()
            repaired = engine.execute(base.enriched_configuration(graph, case["changed"]),
                                      repair_on_alert=True)
            end_to_end = perf_counter() - started
            direct = base.DirectNativeExecutor(base.incomplete_graph(project, organization), "reference")
            reference = direct.execute(case["changed"])
            expected = {n: artifact_digest(v) for n, v in reference.artifacts.items()}
            actual = {n: artifact_digest(v) for n, v in repaired.artifacts.items()}
            records.append(dict(case=case, initial_hashes={n: artifact_digest(v)
                                for n, v in first.artifacts.items()},
                                pre_repair_audit=repaired.metrics.get("pre_repair_audit",
                                    repaired.metrics["observed_audit"]),
                                final_audit=repaired.metrics["observed_audit"],
                                repair_attempts=repaired.metrics["repair_attempts"],
                                forced_nodes=repaired.metrics["repair_forced_nodes"],
                                forced_rebuild_nodes=repaired.metrics["forced_rebuild_nodes"],
                                equality={n: actual[n] == expected[n] for n in expected},
                                elapsed_s=end_to_end))
    payload = dict(environment=ENV, python=sys.version, platform=platform.platform(),
                   seed=os.environ["PYTHONHASHSEED"], cases=records)
    write(destination, payload)
    print(json.dumps({"cases": len(records),
          "repairs": sum(r["repair_attempts"] for r in records),
          "all_equal": all(all(r["equality"].values()) for r in records)}, indent=2))


if __name__ == "__main__":
    main()
