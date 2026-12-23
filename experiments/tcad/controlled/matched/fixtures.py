"""Shared fault fixtures for the two paired studies."""
from dataclasses import replace
import numpy as np
import study as s
from tcad_incremental.evidence import DependencyGraph
from tcad_incremental.workflows import stim_memory as w

GAIN = 1
SCENARIOS = ('explicit','dynamic','helper','seed','alias','global','hidden','combined')


def designs():
    manifest = s.read(s.MANIFEST)
    index = {d['id']: d['configuration'] for d in manifest['designs'] if d['project']=='Stim'}
    return [(key,index[key]) for key in manifest['orders']['original'] if key in index]


def choose(cfg):
    return cfg.get('decoder_mode')


def indirect(cfg, inputs):
    if choose(cfg) == 'zero':
        return np.zeros_like(inputs['samples']['observables'], dtype=np.uint8)
    return w.decode_samples(cfg,inputs)


def get_seed(cfg):
    return cfg['sampler_seed']


def sampler(cfg, inputs):
    return w.sample_circuit(dict(shots=cfg['shots'],sampler_seed=get_seed(cfg)),inputs)


def multiplier():
    return GAIN


def hidden(cfg, inputs):
    return w.build_circuit(dict(cfg,physical_error_rate=cfg['physical_error_rate']*multiplier()),inputs)


def ambient(cfg, inputs):
    return w.build_circuit(dict(cfg,physical_error_rate=cfg['physical_error_rate']*GAIN),inputs)


def altered(cfg, inputs):
    return w.build_circuit(dict(cfg,physical_error_rate=cfg['physical_error_rate']*2),inputs)


def configuration(kind, original, phase):
    cfg = original.copy()
    if kind in ('dynamic','combined'):
        cfg.update(noise_key='alternate_error_rate',alternate_error_rate=cfg['physical_error_rate']*(1+phase))
    if kind=='explicit' and phase:
        cfg['physical_error_rate'] *= 2
    if kind in ('helper','alias','combined'):
        cfg['decoder_mode'] = 'matching' if phase else ('mwpm' if kind=='alias' else 'zero')
    if kind=='seed':
        cfg['sampler_seed'] += phase
    return cfg


def graph(kind, phase, isolation=True):
    dynamic = kind in ('dynamic','combined')
    g = s.base.incomplete_graph('Stim','dynamic' if dynamic else 'explicit')
    nodes = g.producers
    def change(name, fn, reads):
        nodes[name] = replace(nodes[name],produce=fn,reads=reads,implementation=fn.__name__)
    if kind in ('helper','alias','combined'):
        change('predictions',indirect,())
    if kind=='seed':
        change('samples',sampler,('shots',))
    if kind in ('global','snapshot','hidden','version'):
        fn = hidden if kind=='hidden' else ambient
        if kind=='version':
            fn = altered if phase else w.build_circuit
        change('circuit',fn,('distance','rounds'))
    recovered = s.base.audit_graph(g).graph
    if not isolation:
        return DependencyGraph([replace(p,unresolved_accesses=()) for p in recovered.producers.values()])
    return recovered


def hashes(artifacts):
    return {k:s.artifact_digest(v) for k,v in artifacts.items()}


def reference(g,cfg):
    return s.base.DirectNativeExecutor(g,s.ENV).execute(cfg).artifacts
