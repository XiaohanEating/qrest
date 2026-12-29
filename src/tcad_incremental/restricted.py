"""Fail-closed dependency certificates for plain, side-effect-free Python helpers."""
import ast
import inspect
import textwrap
from types import FunctionType
from dataclasses import replace
from .evidence import UnresolvedAccess, DependencyGraph
from .serialization import digest_value, function_fingerprint

class Unsupported(Exception):
    pass

def certify(producer):
    keys=set(producer.reads)
    evidence={}
    active=set()
    def visit(fn,config):
        if not isinstance(fn,FunctionType) or fn in active:
            raise Unsupported('dynamic or recursive call')
        active.add(fn)
        tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):
            raise Unsupported('source')
        body=tree.body[0]
        if body.decorator_list or body.args.defaults or body.args.kwonlyargs or body.args.vararg or body.args.kwarg:
            raise Unsupported('wrapper or optional signature')
        env=inspect.getclosurevars(fn)
        bound={**env.globals,**env.nonlocals}
        params=set(inspect.signature(fn).parameters)
        aliases={config} if config else set()
        code=function_fingerprint(fn)
        state={}
        def expr(n):
            if isinstance(n,ast.Constant):
                return
            if isinstance(n,ast.Name):
                if n.id in aliases: raise Unsupported('configuration escaped')
                if n.id in params:return
                if n.id in bound and type(bound[n.id]) in (int,float,str,bool,type(None)):
                    state[n.id]=bound[n.id]
                    return
                raise Unsupported('non-scalar or unbound value')
            if isinstance(n,ast.Subscript):
                if isinstance(n.value,ast.Name) and n.value.id in aliases:
                    if not isinstance(n.slice,ast.Constant) or type(n.slice.value)!=str:
                        raise Unsupported('computed coordinate')
                    keys.add(n.slice.value)
                else:
                    expr(n.value)
                    expr(n.slice)
                return
            if isinstance(n,ast.Call):
                f=n.func
                if (isinstance(f,ast.Attribute) and f.attr=='get' and isinstance(f.value,ast.Name)
                    and f.value.id in aliases and len(n.args) in (1,2) and not n.keywords):
                    if not isinstance(n.args[0],ast.Constant) or type(n.args[0].value)!=str:
                        raise Unsupported('computed get')
                    keys.add(n.args[0].value)
                    for x in n.args[1:]:expr(x)
                    return
                if not isinstance(f,ast.Name) or f.id in params or f.id in aliases or not isinstance(bound.get(f.id),FunctionType):
                    raise Unsupported('opaque callable')
                callee=bound[f.id]
                if any(k.arg is None for k in n.keywords):raise Unsupported('expanded keywords')
                args=inspect.signature(callee).bind(*n.args,**{k.arg:k.value for k in n.keywords})
                source=None
                for k,v in args.arguments.items():
                    if isinstance(v,ast.Name) and v.id in aliases:
                        if source:raise Unsupported('multiple configuration arguments')
                        source=k
                    else:expr(v)
                state[f.id]=visit(callee,source)
                return
            if isinstance(n,(ast.BinOp,ast.UnaryOp,ast.BoolOp,ast.Compare,ast.IfExp)):
                for child in ast.iter_child_nodes(n):
                    if isinstance(child,ast.expr):expr(child)
                return
            raise Unsupported(type(n).__name__)
        def statements(stmts,top):
            for n in stmts:
                if isinstance(n,ast.Return):expr(n.value)
                elif isinstance(n,ast.If):
                    expr(n.test)
                    statements(n.body,False)
                    statements(n.orelse,False)
                elif (top and isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                      and isinstance(n.value,ast.Name) and n.value.id in aliases and n.targets[0].id not in params|aliases):
                    aliases.add(n.targets[0].id)
                else:raise Unsupported(type(n).__name__)
        statements(body.body,True)
        active.remove(fn)
        return digest_value((code,state))
    try:
        fn=producer.produce
        evidence['closure']=visit(fn,next(iter(inspect.signature(fn).parameters)))
        return replace(producer,reads=tuple(sorted(keys)),implementation=digest_value((producer.implementation,evidence)))
    except (Unsupported,TypeError,ValueError,SyntaxError,OSError,StopIteration,RecursionError) as exc:
        return replace(producer,unresolved_accesses=producer.unresolved_accesses+(UnresolvedAccess(producer.name,str(exc)),))

def certified_graph(graph, trusted=()):
    """Trusted producers require an external, versioned, complete interface."""
    return DependencyGraph([p if p.name in trusted else certify(p) for p in graph.producers.values()])

