"""Audit correspondence of upstream matrix columns with channel probabilities."""
import study as s
import qecc_routing_dependency as u
import numpy as np

def audit(ns,t,p):
    ns['idle_error']=p
    np.random.seed(u.SEED)
    sim=ns['Simulation'](t,u.ROUTING_INTERVAL)
    sim.simulate()
    c=sim.c
    dem=c.detector_error_model()
    assert s.artifact_digest(c)==s.read(s.OUT/'routing'/f'{t}-{p}.json')['circuit']
    def label(items):
        return tuple(sorted((v.is_logical_observable_id(),v.val) for v in items
            if v.is_logical_observable_id() or v.is_relative_detector_id()))
    model=[(label(e.targets_copy()),e.args_copy()[0]) for e in dem if e.type=='error']
    matrix=[label(v.dem_target for v in e.dem_error_terms) for e in c.explain_detector_error_model_errors()]
    probs=dict(model)
    return dict(t=t,p=p,n=len(model),columns=len(matrix),duplicates=len(model)-len(probs),
        misaligned=sum(a!=b for (a,v),b in zip(model,matrix)),
        wrong_prior=sum(v!=probs.get(b) for (a,v),b in zip(model,matrix)),unknown=sum(b not in probs for b in matrix))

if __name__=='__main__':
    ns=u.execute_original_module_prefix()
    s.write(s.OUT/'columns.json',[audit(ns,t,p) for t in u.ROUNDS for p in u.IDLE_ERROR_LEVELS])
