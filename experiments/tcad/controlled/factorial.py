"""Separately score frozen labels, execution reads, and output-changing probes."""
from itertools import product
from pathlib import Path
import tempfile

from study import artifact_equal, OUT, ROOT, ENV, ObservedExecutor, base, execute, freeze, probes, read, train, write

CASES = [
    ("Stim","explicit",None,"noise"), ("Stim","explicit",None,"dem"),
    ("Stim","dynamic",None,"dynamic_primary"), ("Stim","dynamic",None,"dynamic_alternate"),
    ("Quits","explicit","BB","noise"), ("Quits","explicit","HGP","dem"),
    ("Quits","explicit","QLP","noise"), ("Quits","explicit","QLP","dem"),
]


def edges(mapping):
    return {(name,key) for name,keys in mapping.items() for key in keys
            if not key.startswith("__tcad_global__")}


def declarations(graph):
    return edges({n:p.reads for n,p in graph.producers.items()})


def run_case(spec, training, directory):
    project,org,code,change = spec
    case = dict(project=project, organization=org, code=code, change=change)
    case["base"],case["changed"] = base.configuration_for(case)
    graph = base.incomplete_graph(project,org)
    ast,finite,unknown,_ = training
    methods = dict(declared=declarations(graph), static=edges(ast.predicted_reads),
                   finite=declarations(finite), dynamic=edges(base.dynamic_recovery(case)))
    methods["hybrid"] = methods["static"] | methods["finite"]
    reference = base.DirectNativeExecutor(graph,"reference")
    target = reference.execute(case["changed"])
    if change=="dem":
        base_ref = reference.execute(case["base"])
        assert not artifact_equal(target.artifacts["dem"],base_ref.artifacts["dem"])
    runs = {}
    for s,f,p,c in product((0,1),repeat=4):
        label = f"{s}{f}{p}{c}"
        candidate = base.execution_graph(case,s,f,c,ast,finite,unknown)
        engine = ObservedExecutor(candidate,directory/label,ENV,bool(p))
        _,cold = execute(engine,candidate,case["base"])
        actual,log = execute(engine,candidate,case["changed"])
        runs[label] = dict(graph=base.graph_hash(candidate),cold_s=cold["wall_s"],
                           comparison=base.compare_runs(target,actual),**log)

    # The label files and the evaluation-only interventions never feed inference.
    manual = read(ROOT/"results/phase3/phase3-results.json")["ground_truth"]["g1"]["rows"]
    g1 = {(r["producer"],r["coordinate"]) for r in manual if r["project"]==project}
    if org=="dynamic":
        g1.update(map(tuple,read(ROOT/"controlled/dynamic-labels.json")["extra_reads"]))
    held = dict(case,base=case["changed"])
    g2 = edges(base.dynamic_recovery(held))
    tests = probes(held,graph,False)
    tested = {(r["producer"],r["coordinate"]) for r in tests if r["status"]=="executed"}
    g3 = {(r["producer"],r["coordinate"]) for r in tests if r.get("changed")}
    return dict(case=case,runs=runs,methods={k:sorted(v) for k,v in methods.items()},
                labels=dict(g1=sorted(g1),g2=sorted(g2),g3=sorted(g3)),tested=sorted(tested),
                evaluation_probes=tests, unresolved=[n for n,v in ast.unresolved.items() if v],
                producers=len(graph.producers),reference_errors=target.artifacts["logical_failure"]["errors"])


def main():
    path = OUT/"factorial-manifest.json"
    meta = freeze(Path(__file__).resolve())
    if not path.exists():
        write(path,meta)
    if read(path)!=meta:
        raise RuntimeError("Frozen sources changed")
    training = {k:train(*k,True,True) for k in sorted({s[:2] for s in CASES})}
    for i,spec in enumerate(CASES):
        output = OUT/"cases"/f"{i}.json"
        if output.exists():
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            record = run_case(spec,training[spec[:2]],Path(tmp))
            record["training"] = training[spec[:2]][3]
            write(output,record)
        print(i,spec,flush=True)


if __name__=="__main__":
    main()



