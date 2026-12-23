from tcad_incremental.evidence import Producer, DependencyGraph
from tcad_incremental.observed import ObservedExecutor, audit_hits


def graph():
    return DependencyGraph([
        Producer("source",lambda cfg,inputs:cfg[cfg["select"]],reads=("select",),implementation="read"),
        Producer("parity",lambda cfg,inputs: inputs["source"]%2,predecessors=("source",),implementation="parity")
    ])


def test_changed_dynamic_target_persists_across_instances(tmp_path):
    first = ObservedExecutor(graph(),tmp_path,"test")
    first.execute(dict(select="x",x=3,y=2))
    new = ObservedExecutor(graph(),tmp_path,"test")
    result = new.execute(dict(select="x",x=4,y=2))
    assert result.artifacts["source"]==3
    assert audit_hits(result)=={"changes":[["source","x"]],"missing_trace":[]}


def test_untouched_branch_and_parent_content(tmp_path):
    run = ObservedExecutor(graph(),tmp_path,"test")
    run.execute(dict(select="x",x=3,y=2))
    result = run.execute(dict(select="x",x=3,y=7))
    assert not audit_hits(result)["changes"]
    result.provenance["source"]["artifact_id"]="different"
    assert ["parity","source"] in audit_hits(result)["changes"]


def test_missing_trace_is_not_a_clean_hit(tmp_path):
    engine = ObservedExecutor(graph(),tmp_path,"test",False)
    engine.execute(dict(select="x",x=3))
    result = engine.execute(dict(select="x",x=3))
    assert set(audit_hits(result)["missing_trace"])=={"source","parity"}


def test_change_of_observation_mode_separates_cache_entries(tmp_path):
    ObservedExecutor(graph(),tmp_path,"test",False).execute(dict(select="x",x=3))
    result = ObservedExecutor(graph(),tmp_path,"test").execute(dict(select="x",x=4))
    assert result.artifacts["source"]==4
    assert result.metrics["reused_nodes"]==0


def test_audit_alert_invalidates_and_recomputes_affected_closure(tmp_path):
    incomplete = DependencyGraph([
        Producer("source", lambda cfg, inputs: cfg["x"], reads=("select",),
                 implementation="hidden-x-read"),
        Producer("parity", lambda cfg, inputs: inputs["source"] % 2,
                 predecessors=("source",), implementation="parity")])
    engine = ObservedExecutor(incomplete, tmp_path, "repair-test")
    engine.execute({"select": "x", "x": 3})
    repaired = engine.execute({"select": "x", "x": 4}, repair_on_alert=True)
    assert repaired.artifacts["source"] == 4
    assert repaired.artifacts["parity"] == 0
    assert repaired.metrics["pre_repair_audit"]["changes"] == [["source", "x"]]
    assert repaired.metrics["repair_forced_nodes"] == ["source"]
    assert repaired.metrics["repair_attempts"] == 1
    assert not repaired.metrics["observed_audit"]["changes"]
    assert repaired.metrics["forced_rebuild_nodes"] == 2


def test_clean_hit_does_not_trigger_repair(tmp_path):
    engine = ObservedExecutor(graph(), tmp_path, "repair-test")
    engine.execute({"select": "x", "x": 3, "y": 1})
    result = engine.execute({"select": "x", "x": 3, "y": 2}, repair_on_alert=True)
    assert result.metrics["repair_attempts"] == 0
    assert result.metrics["forced_rebuild_nodes"] == 0

