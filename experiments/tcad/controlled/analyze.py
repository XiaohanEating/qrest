"""Recompute contrasts, data isolation checks and paired cost estimates."""
from collections import Counter
from itertools import product
from math import isclose
from statistics import geometric_mean

import numpy as np

from study import OUT, PROJECT, digest, groups, read, write


def check_training(rows,anchor):
    assert anchor.get("distance") != 5 and anchor.get("code") != "QLP"
    assert anchor.get("noise_key") != "alternate_error_rate"
    for row in rows:
        assert row["coordinate"] not in {"alternate_error_rate","noise_key"}
        if row["coordinate"]=="code":
            assert row["variant"]!="QLP"
        if row["coordinate"]=="distance":
            assert row["variant"]!=5


def rebuild(row):
    return sum(v!="reused" for v in row["status"].values())


def analyze_cases():
    counts = {level:{} for level in ("g1","g2","g3")}
    variants = {}
    summaries = {}
    effects = {module:Counter() for module in ("static","finite","audit","conservative")}
    confusion = Counter(dict(tp=0,fp=0,tn=0,fn=0))
    unknown = Counter()
    for i in range(8):
        d=read(OUT/"cases"/f"{i}.json")
        check_training(d["training"]["probes"],d["training"]["anchor"])
        unknown.update(nodes=d["producers"],unresolved=len(d["unresolved"]),
                       probe_failures=sum(r["status"]!="executed" for r in d["evaluation_probes"]))
        for level,truth in d["labels"].items():
            truth=set(map(tuple,truth))
            declared=set(map(tuple,d["methods"]["declared"]))
            for method,edges in d["methods"].items():
                pred=set(map(tuple,edges))
                if level=="g3":
                    pred &= set(map(tuple,d["tested"]))
                counts[level].setdefault(method,Counter()).update(
                    tp=len(pred & truth),fp=len(pred-truth),fn=len(truth-pred),
                    missing=len(truth-declared), recovered=len((truth-declared)&pred))
        runs=d["runs"]
        summaries[f"{d['case']['project']}-{d['case']['organization']}-{d['case']['code']}-{d['case']['change']}"] = {
            "probes": d["evaluation_probes"], "case": d["case"]}
        assert len(runs)==16
        for bits in product("01",repeat=4):
            k="".join(bits)
            r=runs[k]
            comparison=r["comparison"]
            diff=comparison["inconsistent_run"]
            assert diff == (not all(comparison["artifact_equality"].values()))
            if k[2]=="1":
                assert not r["audit"]["missing_trace"]
                flagged=bool(r["audit"]["changes"])
                confusion[("t" if flagged==diff else "f")+("p" if flagged else "n")]+=1
                off=runs[k[:2]+"0"+k[3]]
                assert (r["status"],r["hashes"],r["graph"])==(off["status"],off["hashes"],off["graph"])
            else:
                assert r["audit"] is None
            variants.setdefault(k,Counter()).update(
                n=1,diff=diff,science=not comparison["artifact_equality"]["logical_failure"],
                rebuilt=rebuild(r),audit_s=r["audit_s"],wall_s=r["wall_s"],
                alarms=bool(r["audit"] and r["audit"]["changes"]))
            for j,module in enumerate(effects):
                if k[j]=="1":
                    other=runs[k[:j]+"0"+k[j+1:]]
                    effects[module].update(n=1,rebuilt=rebuild(r)-rebuild(other),
                        diff=diff-other["comparison"]["inconsistent_run"],
                        science=other["comparison"]["artifact_equality"]["logical_failure"]-
                                comparison["artifact_equality"]["logical_failure"])
    for methods in counts.values():
        for row in methods.values():
            row["recall"]=row["tp"]/(row["tp"]+row["fn"])
            row["precision"]=row["tp"]/(row["tp"]+row["fp"])
    return dict(scores=counts,variants=variants,effects=effects,confusion=confusion,coverage=unknown,cases=summaries)


def analyze_campaigns():
    pairs=[]
    pids=set()
    for group,project,ids in groups():
        stats={"group":group,"n":len(ids)}
        ref=None
        for method in ("full","safe"):
            d=read(OUT/group/(method+".json"))
            assert d["group"]==group and d["method"]==method
            check_training(d["probes"],d["anchor"])
            pids.add(d["pid"])
            rows=d["rows"]
            assert [r["id"] for r in rows]==ids
            assert isclose(d["total_s"],d["setup_s"]+sum(r["wall_s"] for r in rows))
            assert all(not r["audit"]["missing_trace"] for r in rows)
            if ref is None:
                ref=[r["reference"] for r in rows]
            assert ref==[r["reference"] for r in rows]
            # One complete anchor DAG plus one producer invocation per attempted intervention.
            if method == "full":
                assert set(r["producer"] for r in d["probes"]) == set(rows[0]["status"])
            else:
                assert not d["probes"]
            probe_calls = (len(d["probes"])+len(rows[0]["status"])) if d["probes"] else 0
            stats[method]=dict(probe_calls=probe_calls,total_calls=probe_calls+sum(map(rebuild,rows)),wall=d["total_s"],setup=d["setup_s"],rss=d["peak_rss"],
                cold=rows[0]["wall_s"],warm=sum(r["wall_s"] for r in rows[1:]),
                rebuilt=sum(map(rebuild,rows)),alerts=sum(bool(r["audit"]["changes"]) for r in rows),
                diff=sum(r["hashes"]!=r["reference"] for r in rows),
                science=sum(r["hashes"]["logical_failure"]!=r["reference"]["logical_failure"] for r in rows),
                audit=sum(r["audit_s"] for r in rows),
                written=sum(r["store"]["bytes_written"] for r in rows))
        stats["ratio"]=stats["full"]["wall"]/stats["safe"]["wall"]
        pairs.append(stats)
    totals={m:dict(sum((Counter(pair[m]) for pair in pairs),Counter())) for m in ("full","safe")}
    for m in totals:
        for name in ("alerts","diff","science","probe_calls"):
            totals[m][name]=sum(pair[m][name] for pair in pairs)
        totals[m]["max_rss"]=max(pair[m]["rss"] for pair in pairs)
        totals[m].pop("rss",None)
    ratios=[p["ratio"] for p in pairs]
    clusters=[geometric_mean(ratios[i:i+2]) for i in range(0,len(pairs),2)]
    interval=np.quantile([geometric_mean(x) for x in product(clusters,repeat=4)],[.025,.975])
    reductions={}
    for metric in ("rebuilt","written","total_calls"):
        clusters=[pairs[i:i+2] for i in range(0,len(pairs),2)]
        def savings(groups):
            full=sum(row["full"][metric] for group in groups for row in group)
            safe=sum(row["safe"][metric] for group in groups for row in group)
            return 1-full/safe
        estimates=[savings(sample) for sample in product(clusters,repeat=4)]
        reductions[metric]=dict(point=savings(clusters),interval=np.quantile(estimates,[.025,.975]).tolist())
    return dict(reductions=reductions,pairs=pairs,totals=totals,pids=len(pids),n=sum(p["n"] for p in pairs),
                ratio=geometric_mean(ratios),interval=interval.tolist())


if __name__=="__main__":
    for label in ("campaign","factorial"):
        meta=read(OUT/(label+"-manifest.json"))
        if meta["environment"].startswith("3.11.17") is False:
            raise AssertionError(label)
    summary=dict(campaigns=analyze_campaigns(),factorial=analyze_cases())
    if (OUT/"summary.json").exists():
        stamp=__import__("datetime").datetime.now().strftime("%Y%m%dT%H%M%S")
        write(OUT/f"summary-{stamp}.json",summary)
        write(OUT/f"checksums-{stamp}.json",{p.relative_to(OUT).as_posix():digest(p)
            for p in OUT.rglob("*.json") if p.name not in {"checksums.json","acceptance.json"} and "tests" not in p.parts})
        raise SystemExit(0)
    write(OUT/"summary.json",summary)
    write(OUT/"checksums.json",{p.relative_to(OUT).as_posix():digest(p)
        for p in OUT.rglob("*.json") if p.name not in {"checksums.json","acceptance.json"} and "tests" not in p.parts})


