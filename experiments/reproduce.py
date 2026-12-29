"""Check archived measurements or run the original drivers in an isolated directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import geometric_mean, mean
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STUDY = Path("research/tcad-incremental-2026-12-20")
DRIVERS = Path("experiments/tcad")
SERIES = ("sharing", "scalability")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_release():
    """Verify the Git snapshot, including each experiment's frozen source list."""
    entries = (DATA / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        raw = (ROOT / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    for name in SERIES:
        for rel, digest in load(DATA / name / "manifest.json")["source"].items():
            path = Path(rel)
            if path.is_relative_to(STUDY / "results"):
                source = DATA / path.relative_to(STUDY / "results")
            elif path.is_relative_to(STUDY):
                source = DATA / path.relative_to(STUDY)
            else:
                source = ROOT / path
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen source mismatch for {rel}")
    print(f"Checked {len(entries)} release files and both experiment source lists.")


def summarize(data):
    """Compute headline results directly from runs, without importing simulation packages."""
    sharing = data / "sharing"
    spec = load(sharing / "manifest.json")
    pairs = []
    whole, stage = [], []
    for plan in spec["rows"]:
        for batch in range(spec["batches"]):
            path = sharing / "runs" / f"{batch}-{plan['id']:03}.json"
            record = load(path)
            runs = record["runs"]
            if (record["batch"], record["id"]) != (batch, plan["id"]):
                raise ValueError(f"Unexpected plan or batch in {path}")
            if set(runs) != set(spec["methods"]) or any(
                run["wrong"] or run["summary"] for run in runs.values()
            ):
                raise ValueError(f"Missing method or comparison mismatch in {path}")
            calls = runs["direct"]["calls"]
            whole.append(1 - runs["whole"]["calls"] / calls)
            stage.append(1 - runs["explicit"]["calls"] / calls)
            pairs.append((runs["direct"]["wall"], runs["qrest"]["wall"]))
    direct, qrest = map(sum, zip(*pairs))
    print(f"{len(pairs)} pairs. Mean calls eliminated with full retention: "
          f"whole task {mean(whole):.1%}, stages {mean(stage):.1%}.")
    print(f"Direct {direct:.2f} s, QReST {qrest:.2f} s, savings {1-qrest/direct:.1%}. "
          f"Geometric mean ratio {geometric_mean(q/d for d,q in pairs):.3f}.")

    scale = data / "scalability"
    cells = load(scale / "manifest.json")["rows"]
    for name, cell in cells.items():
        baseline = load(scale / "runs" / f"{name}-direct.json")
        requests = cell["requests"]
        calls = {}
        for method in cell["methods"]:
            run = load(scale / "runs" / f"{name}-{method}.json")
            if len(run["rows"]) != len(requests) or run["rows"] != baseline["rows"]:
                raise ValueError(f"Output mismatch in {name} for {method}")
            calls[method] = sum(run["calls"].values())
        if name.startswith("10000-"):
            print(f"{name}: {calls}. QReST without a sample cap eliminates "
                  f"{1-calls['qrest']/calls['direct']:.1%} of calls.")
    requests = cells["suppression"]["requests"]
    batches = {(c["d"], c["p"], c["seed"], c["shots"]) for c in requests}
    print(f"Suppression: {sum(b[-1] for b in batches):,} physical shots, "
          f"{sum(c['shots'] for c in requests):,} labels per method. "
          "All recorded failure counts and output digests agree.")


def reproduce(work, fresh):
    """Map the distribution layout to the paths used by the frozen experiments."""
    base = work / STUDY
    results = base / "results"
    for group in (*SERIES, "sharing_analysis"):
        target = work / DRIVERS / group
        target.mkdir(parents=True)
        for path in (ROOT / DRIVERS / group).glob("*.py"):
            shutil.copyfile(path, target / path.name)
    for group in SERIES:
        (base / group).mkdir(parents=True)
        shutil.copyfile(DATA / group / "protocol.md", base / group / "protocol.md")
        directory = results / group
        directory.mkdir(parents=True)
        if not fresh:
            for path in (DATA / group).glob("*.json"):
                shutil.copyfile(path, directory / path.name)
            shutil.copytree(DATA / group / "runs", directory / "runs")
    for name in ("phase3/workload-manifest.json", "matched-p0/summary.json"):
        (results / name).parent.mkdir(parents=True)
        shutil.copyfile(DATA / name, results / name)
    shutil.copytree(ROOT / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if fresh:
        quits = next((ROOT / "third_party").glob("quits-*"))
        shutil.copytree(quits, work / "third_party" / quits.name,
                        ignore=shutil.ignore_patterns("__pycache__"))
    settings = load(DATA / "sharing/manifest.json")["settings"]
    env = dict(os.environ, PYTHONPATH=str(work / "src"), PYTHONUTF8="1", **settings)
    env.pop("PYTHONOPTIMIZE", None)  # The archived validators use Python assertions.

    def run(script):
        subprocess.run([sys.executable, "-u", str(work / DRIVERS / script)],
                       cwd=work, env=env, check=True)

    if fresh:
        run("sharing_analysis/structure.py")
        run("sharing/campaign.py")
        run("scalability/campaign.py")
        run("scalability/quotient.py")
    run("sharing_analysis/statistics_plan.py")
    run("sharing_analysis/verify.py")
    run("scalability/statistics.py")
    run("scalability/verify.py")
    summarize(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--analyze", action="store_true", help="rebuild statistics in temporary storage")
    mode.add_argument("--rerun", type=Path, metavar="NEW_DIRECTORY", help="run both simulation campaigns")
    args = parser.parse_args()
    check_release()
    if args.rerun:
        destination = args.rerun.resolve()
        if destination.is_relative_to(ROOT):
            parser.error("Choose a new directory outside the repository.")
        destination.mkdir(parents=True, exist_ok=False)
        reproduce(destination, fresh=True)
    elif args.analyze:
        with TemporaryDirectory(prefix="qrest-") as folder:
            reproduce(Path(folder), fresh=False)
    else:
        summarize(DATA)


if __name__ == "__main__":
    main()
