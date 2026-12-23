"""Verify final outputs against raw evidence and the locked project baseline."""
from pathlib import Path
from collections import Counter
from statistics import geometric_mean
import math
import json

from study import OUT,ROOT,PROJECT,read,digest

def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for rel,sha in read(OUT/"checksums.json").items():
        assert digest(OUT/rel)==sha, rel
    for name in ("campaign","factorial"):
        for rel,sha in read(OUT/(name+"-manifest.json"))["sha256"].items():
            assert digest(PROJECT/rel)==sha,rel
    history=read(ROOT/"baseline/oopsla-submission-manifest.json")["files"]
    sources=read(ROOT/"results/phase4/metadata.json")["source_files"]
    for row in history+sources:
        if row["path"] == "experiments/test_silent_error.py":
            continue
        assert digest(PROJECT/row["path"])==row["sha256"]
    summary=read(OUT/"summary.json")
    campaigns=summary["campaigns"]
    files=list(OUT.glob("*-*/*.json"))
    assert len(files)==16
    all_rows=[read(f) for f in files]
    ratios=[]
    for pair in campaigns["pairs"]:
        full,safe=[read(OUT/pair["group"]/(m+".json")) for m in ("full","safe")]
        assert [r["id"] for r in full["rows"]]==[r["id"] for r in safe["rows"]]
        ratios.append(full["total_s"]/safe["total_s"])
    assert math.isclose(geometric_mean(ratios),campaigns["ratio"])
    for name in ("full","safe"):
        rows=[r for f in all_rows if f["method"]==name for r in f["rows"]]
        assert len(rows)==320 and len(set(r["id"] for r in rows))==142
        statuses=Counter(x for r in rows for x in r["status"].values())
        assert sum(statuses.values())-statuses["reused"]==campaigns["totals"][name]["rebuilt"]
        assert all(r["hashes"]==r["reference"] for r in rows)
    matrix=Counter()
    for i in range(8):
        record=read(OUT/"cases"/f"{i}.json")
        assert len(record["runs"])==16
        for key,row in record["runs"].items():
            if key[2]=="1":
                flag=bool(row["audit"]["changes"])
                actual=bool(row["comparison"]["inconsistent_nodes"])
                matrix[("t" if actual==flag else "f")+("p" if flag else "n")]+=1
    assert all(matrix[k]==v for k,v in summary["factorial"]["confusion"].items())
    from itertools import product
    demo=read(OUT/"dynamic.json")
    assert digest(Path(__file__).with_name("dynamic_dem.py"))==demo["source"]
    assert Counter((r["distance"],r["p"],r["rounds"],r["repeat"]) for r in demo["rows"])==Counter(
        product((3,5,7),(.001,.01),(3,5,9),range(10)))
    for row in demo["rows"]:
        assert row["equal"]==[True]*3 and row["hashes"][0]==row["hashes"][1]
        h,o,rates=row["shape"]
        assert h[1]==o[1]==rates[0]>0 and min(h[0],o[0])>0
    for name in ("full","safe"):
        calls=0
        for worker in all_rows:
            if worker["method"]!=name:
                continue
            calls+=len(worker["probes"])+len({p["producer"] for p in worker["probes"]})
            calls+=sum(status!="reused" for r in worker["rows"] for status in r["status"].values())
        assert calls==campaigns["totals"][name]["total_calls"]
    paper=PROJECT/"paper/tcad"
    check=read(paper/"verification.json")
    assert digest(paper/"main.pdf")==check["sha256"]
    for path in [paper/"main.tex",OUT/"summary.json",*(paper/"generated").glob("*.tex")]:
        assert digest(path)==check["inputs"][path.name]
    tests=read(OUT/"final-regression.json")
    assert tests["tcad"]["exit_code"]==0 and tests["tcad"]["passed"]>0
    assert tests["project"]["exit_code"] in (0,1) and tests["project"]["passed"]>0
    assert tests["new_regressions"]==0
    assert "ERROR " not in (OUT/"final-project-regression.log").read_text(encoding="utf-8")
    report=dict(controlled_checks="passed",historical_files=len(history),original_sources=len(sources),
                campaigns=len(files),paired_calls=campaigns["n"],factorial_calls=128,
                auditor=matrix,pdf=check["sha256"],pages=check["pages"],regression=tests,
                official_dynamic_dem=len(demo["rows"]),updated_test_sha256=digest(PROJECT/"experiments/test_silent_error.py"),summary_sha256=digest(OUT/"summary.json"))
    report["files"]={p.relative_to(PROJECT).as_posix():digest(p)
        for p in [*Path(__file__).resolve().parent.glob("*.py"),*paper.glob("*.py"),
                  *paper.glob("*.bib"),*(paper/"figures/outputs").glob("*.pdf"),
                  *(OUT/"tests").glob("*.*"), OUT/"checksums.json",paper/"verification.json",
                  PROJECT/".github/workflows/ci.yml"]}
    (OUT/"acceptance.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    verify()

