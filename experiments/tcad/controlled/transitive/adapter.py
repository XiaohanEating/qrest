"""Explicit node adapters for Mandala. Graph stable within each fresh database."""
from tcad_incremental.serialization import dump_artifact,load_artifact
from tcad_incremental.workflows import stim_memory as w

graph = None
calls = []


def produce(name, options, parents, factor):
    calls.append(name)
    inputs = {k:load_artifact(v) for k,v in parents.items()}
    if factor is not None:
        options = dict(options,physical_error_rate=options['physical_error_rate']*factor)
        fn = w.build_circuit
    else:
        fn = graph.producers[name].produce
    return dump_artifact(fn(options,inputs))


def arguments(name,cfg):
    if 'code' in graph.producers:
        return cfg.copy()
    keys = dict(circuit=['distance','rounds','physical_error_rate','noise_key','alternate_error_rate'],
                dem=['decompose_errors'],samples=['shots','sampler_seed'],
                predictions=['decoder_mode'],logical_failure=[])
    return {k:cfg[k] for k in keys[name] if k in cfg}
