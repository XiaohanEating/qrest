"""Locked test-only producers. No imports by the analysis implementation."""
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import fixtures as f
from tcad_incremental.workflows import stim_memory as w

LEVEL = 1
BOX = SimpleNamespace(value=1)
FILE = Path('unset')


def layer3():
    return LEVEL


def layer2():
    return layer3()


def deep(cfg, inputs):
    return w.build_circuit(dict(cfg, physical_error_rate=cfg['physical_error_rate']*layer2()),inputs)


def capture():
    state = [1]
    def closed(cfg, inputs):
        return w.build_circuit(dict(cfg, physical_error_rate=cfg['physical_error_rate']*state[0]),inputs)
    return closed, state


closed, STATE = capture()


def attribute(cfg, inputs):
    return w.build_circuit(dict(cfg, physical_error_rate=cfg['physical_error_rate']*BOX.value),inputs)


def unit():
    return 1


def double():
    return 2


def dispatch(cfg, inputs):
    selected = (unit,double)[cfg['choice']]
    return w.build_circuit(dict(cfg, physical_error_rate=cfg['physical_error_rate']*selected()),inputs)


def external(cfg, inputs):
    return w.build_circuit(dict(cfg, physical_error_rate=cfg['physical_error_rate']*int(FILE.read_text())),inputs)


CASES = (deep,closed,attribute,dispatch,external)


def change(kind, phase, path):
    global LEVEL, FILE
    LEVEL = 1+phase
    BOX.value = LEVEL
    STATE[0] = LEVEL
    FILE = path
    if kind=='external':
        FILE.write_text(str(LEVEL))


def cases():
    for key,cfg in f.designs():
        for fn in CASES:
            g = f.s.base.incomplete_graph('Stim')
            g.producers['circuit'] = replace(g.producers['circuit'],produce=fn,implementation=fn.__name__)
            yield key,fn.__name__,dict(cfg,choice=0),dict(cfg,choice=int(fn is dispatch)),g
