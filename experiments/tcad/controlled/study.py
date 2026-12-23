"""Paired experiments with frozen development-only recovery and isolated caches."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(PROJECT / "src")]
import run_rq2_rq6_supplement as base
from tcad_incremental.observed import ObservedExecutor
from tcad_incremental.serialization import artifact_digest, artifact_equal
from tcad_incremental.metrics import peak_rss_bytes

ROOT = base.RESEARCH
OUT = ROOT / "results" / os.environ.get("TCAD_CONTROLLED_OUT", "controlled")
MANIFEST = ROOT / "results/phase3/workload-manifest.json"
ENV = platform.python_version() + ";" + ";".join(f"{p}={version(p)}" for p in
    ("stim", "numpy", "pymatching", "quits", "joblib", "ldpc"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(script):
    files = [HERE/"study.py", script, Path(base.__file__), MANIFEST, ROOT/"controlled/protocol.md",
             ROOT/"controlled/dynamic-labels.json", ROOT/"results/phase3/phase3-results.json"]
    files += sorted((PROJECT/"src/tcad_incremental").rglob("*.py"))
    return {"environment":ENV, "executable":sys.executable, "seed":os.environ["PYTHONHASHSEED"],
            "sha256":{p.relative_to(PROJECT).as_posix():digest(p) for p in files}}


def anchor(project, organization):
    case = dict(project=project, organization=organization, code="HGP", change="noise")
    case["base"], _ = base.configuration_for(case)
    return case


def probes(case, graph, training):
    cfg = case["base"]
    initial = base.DirectNativeExecutor(graph,"probe").execute(cfg)
    rows = []
    for name in graph.topological_order:
        p = graph.producers[name]
        inputs = {n:initial.artifacts[n] for n in p.predecessors}
        for key in sorted(cfg):
            if training and key in {"noise_key","alternate_error_rate"}:
                continue
            other = base.variant_configuration(case,key)
            if training and key == "distance":
                other[key] = 7
            if training and key == "code":
                other[key] = "BB"
            if training and (other.get("code")=="QLP" or other.get("distance")==5):
                raise AssertionError("Holdout probe")
            row = dict(producer=name,coordinate=key,variant=other[key])
            try:
                value = p.produce(other,inputs)
                row.update(status="executed",changed=not artifact_equal(value,initial.artifacts[name]),
                           digest=artifact_digest(value))
            except Exception as exc:
                row.update(status="execution_failure",error=str(exc))
            rows.append(row)
    return rows


def train(project, organization, static, finite):
    case = anchor(project,organization)
    graph = base.incomplete_graph(project, organization)
    start = perf_counter()
    ast = base.audit_graph(graph) if static else None
    ast_s = perf_counter()-start if static else 0
    start = perf_counter()
    rows = probes(case,graph,True) if finite else []
    recovered, _, unknown = base.finite_recovery(case,[r for r in rows if r["status"]=="executed"]) if finite else (None,None,{})
    probe_s = perf_counter()-start if finite else 0
    return ast,recovered,unknown,dict(ast_s=ast_s,probe_s=probe_s,probes=rows,anchor=case["base"])


def execute(executor,graph,cfg):
    start = perf_counter()
    result = executor.execute(base.enriched_configuration(graph,cfg))
    elapsed = perf_counter()-start
    log = dict(wall_s=elapsed, audit_s=result.metrics["observed_audit_s"],
               audit=result.metrics["observed_audit"], store=result.metrics["store"],
               status={n:item["status"] for n,item in result.nodes.items()},
               errors=result.artifacts["logical_failure"]["errors"],
               hashes={n:artifact_digest(v) for n,v in result.artifacts.items()})
    return result,log


def groups():
    manifest = read(MANIFEST)
    for project in ("Stim","Quits"):
        for split in ("development","holdout"):
            ids = {d["id"] for d in manifest["designs"] if d["project"]==project and d["split"]==split}
            for order in ("revisit","random"):
                group = f"{project}-{split}-{order}"
                yield group,project,[i for i in manifest["orders"][order] if i in ids]


def worker(group, method):
    manifest = read(MANIFEST)
    configs = {d["id"]:d["configuration"] for d in manifest["designs"]}
    _,project,ids = next(g for g in groups() if g[0]==group)
    full = method=="full"
    with tempfile.TemporaryDirectory(dir=OUT) as path:
        start = perf_counter()
        ast,finite,unknown,timing = train(project,"explicit",full,full)
        graph = base.execution_graph(anchor(project,"explicit"),full,full,True,ast,finite,unknown)
        executor = ObservedExecutor(graph,path,ENV)
        setup = perf_counter()-start
        rows = []
        for key in ids:
            _,row = execute(executor,graph,configs[key])
            rows.append(dict(id=key,**row))
        peak = peak_rss_bytes()
        # Reference, metadata hashing, and report serialization are outside method timers.
        direct = base.DirectNativeExecutor(base.incomplete_graph(project),"unkeyed")
        for row in rows:
            ref = direct.execute(configs[row["id"]])
            row["reference"] = {n:artifact_digest(v) for n,v in ref.artifacts.items()}
        total = setup+sum(r["wall_s"] for r in rows)
        write(OUT/group/(method+".json"),dict(group=group,method=method,pid=os.getpid(),setup_s=setup,
              **timing,peak_rss=peak,total_s=total,rows=rows))
        print(group,method,len(rows),round(total,3),flush=True)


def campaigns():
    path = OUT/"campaign-manifest.json"
    metadata = freeze(Path(__file__).resolve())
    if not path.exists():
        write(path,metadata)
    for i,(group,_,_) in enumerate(groups()):
        for method in (("full","safe") if (i+i//2)%2==0 else ("safe","full")):
            if read(path)!=freeze(Path(__file__).resolve()):
                raise RuntimeError("Frozen inputs changed")
            if not (OUT/group/(method+".json")).exists():
                subprocess.run([sys.executable,str(Path(__file__).resolve()),group,method],check=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        campaigns()
    else:
        worker(*sys.argv[1:])


