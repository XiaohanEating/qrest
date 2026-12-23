from __future__ import annotations

import hashlib
import json
from pathlib import Path

import run_rq_experiments as base


def legal_joint_configuration(project, configuration, coordinates):
    result = dict(configuration)
    changes = dict(base.perturbations(project, configuration))
    for coordinate in sorted(coordinates):
        if coordinate in changes:
            result[coordinate] = changes[coordinate][coordinate]
    if not coordinates:
        coordinate = "noise" if project == "Quits" else "physical_error_rate"
        return dict(changes[coordinate])
    if project == "Quits" and len(coordinates) > 1:
        if result["code"] == "BB":
            result["decoder"] = "BP-OSD"
            if result["extractor"] == "cardinal":
                result["extractor"] = "custom"
        elif result["extractor"] == "custom":
            result["extractor"] = "cardinal"
        result["decompose_errors"] = result["decoder"] == "PyMatching"
    return result


def main() -> int:
    base.changed_configuration = legal_joint_configuration
    status = base.main()
    path = base.OUT / "rq-results.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    script = Path(__file__).resolve()
    report["metadata"].update({
        "script": "experiments/tcad/run_rq_experiments_v2.py",
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "joint_perturbation_rule": "Apply every coordinate change, then enforce code/extractor/decoder/DEM compatibility",
    })
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
