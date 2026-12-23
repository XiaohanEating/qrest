"""Per-request summaries for named Python helpers. Serial stable-state execution."""
import ast
import inspect
import textwrap
from dataclasses import replace
from types import FunctionType, ModuleType

from tcad_incremental.evidence import DependencyGraph, UnresolvedAccess, DependencyEvidence, EvidenceState
from tcad_incremental.recovery import ConfigurationVisitor
from tcad_incremental.serialization import digest_value, function_fingerprint


def summarize(producer):
    seen, keys, state, unknown = set(), set(), {}, set()

    def visit(fn, config):
        if (fn,config) in seen:
            return
        seen.add((fn,config))
        name = fn.__module__ + '.' + fn.__qualname__
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            bindings = inspect.getclosurevars(fn)
        except (TypeError, OSError, ValueError, SyntaxError):
            unknown.add(name)
            return
        state[name + ':code'] = function_fingerprint(fn)
        if config:
            visitor = ConfigurationVisitor(config, None)
            visitor.visit(tree)
            keys.update(visitor.coordinates)
            unknown.update(visitor.unresolved)
        env = {**bindings.globals, **bindings.nonlocals}
        for key, value in env.items():
            if isinstance(value, ModuleType):
                continue  # imported backends are pinned separately
            if isinstance(value, FunctionType):
                visit(value,None)
                continue
            if inspect.isclass(value) or inspect.isbuiltin(value):
                continue
            try:
                state[name+':'+key] = digest_value(value)
            except (TypeError, RecursionError):
                unknown.add(name+':'+key)
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call):
                continue
            if isinstance(node.func,ast.Attribute):
                if node.func.attr in ('read_text','read_bytes','open','getenv'):
                    unknown.add('external input')
                continue
            if not isinstance(node.func,ast.Name):
                unknown.add('computed callable')
                continue
            target = node.func.id
            if target in ('open','eval','exec','globals','locals','getattr'):
                unknown.add(target)
            callee = env.get(target)
            if isinstance(callee,FunctionType):
                if config:
                    try:
                        args = inspect.signature(callee).bind_partial(*node.args,**{k.arg:k.value for k in node.keywords})
                    except TypeError:
                        unknown.add(target)
                        continue
                    for arg, value in args.arguments.items():
                        if isinstance(value,ast.Name) and value.id==config:
                            visit(callee,arg)
            elif target not in bindings.builtins and target not in env:
                unknown.add('indirect call '+target)

    root = producer.produce
    visit(root,next(iter(inspect.signature(root).parameters),None))
    return keys,state,unknown


def recover(graph, isolate):
    result, evidence = [], {}
    for p in graph.producers.values():
        keys, state, unknown = summarize(p)
        evidence[p.name] = state
        unres = p.unresolved_accesses + tuple(UnresolvedAccess(p.name,u) for u in sorted(unknown))
        source = DependencyEvidence(EvidenceState.SOURCE_DERIVED,'reachable helper argument')
        result.append(replace(p,reads=tuple(sorted(set(p.reads)|keys)),
            coordinate_evidence={**p.coordinate_evidence,**{k:source for k in keys}},
            implementation=digest_value((p.implementation,state)),
            unresolved_accesses=unres if isolate else ()))
    return DependencyGraph(result),evidence
