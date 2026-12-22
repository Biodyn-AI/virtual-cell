"""Prepare an isolated synthetic contract without importing its CPU runtime."""
import ast
import hashlib
import importlib.machinery
import importlib.metadata
import math
from pathlib import Path
import re
import sys

ARGUMENTS=['rhs','rhs_stress','y0','Ca_stress','Ca_index','params','times','rtol',
    'atol','tmax_init','pcoeff','icoeff','dcoeff','solver','dt0','n_chekpoints']


def helper_definition(source, expected_sha256):
    """Select one original AST function; never evaluate its enclosing module."""
    if hashlib.sha256(source).hexdigest()!=expected_sha256:
        raise ValueError('Exact helper source hash required')
    found=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
           and node.name=='solve_traj_timeDepCaMKK']
    if len(found)!=1:raise ValueError('Exactly one selected helper required')
    node=found[0]
    arguments=[argument.arg for argument in node.args.args]
    if (node.decorator_list or arguments!=ARGUMENTS or node.args.vararg
            or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs):
        raise ValueError('Unsupported helper signature or decorator')
    if any(isinstance(item,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.Lambda))
           for item in ast.walk(node)):
        raise ValueError('Helper contains unreviewed imports or scope changes')
    local=set(arguments)|{item.id for item in ast.walk(node)
                             if isinstance(item,ast.Name) and isinstance(item.ctx,ast.Store)}
    free={item.id for item in ast.walk(node)
             if isinstance(item,ast.Name) and isinstance(item.ctx,ast.Load)}-local
    if not free<={'dfrx','jnp','int'}:
        raise ValueError('Unreviewed helper global dependency')
    defaults=dict(zip(arguments[len(arguments)-len(node.args.defaults):],
                      [ast.unparse(value) for value in node.args.defaults]))
    fingerprint=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
    return node,{'ast_sha256':fingerprint,'argument_order':arguments,
                 'defaults':defaults,'free_names':sorted(free)}


def require_contract(plan, actual, expected):
    if (actual!=expected or plan.get('schema')!='ampk_synthetic_cpu_contract_v1'
            or plan.get('status')!='FROZEN_ROOT_REVIEWED'
            or plan.get('action')!='synthetic_cpu_api_only'
            or plan.get('human_model_calls') is not False):
        raise ValueError('Exact frozen synthetic-only contract required')


def synthetic_exact(initial, rates, t):
    """Closed solution of dA=-a*A; dC=b*A-c*C (synthetic coordinates)."""
    a,b,c=rates
    if a==c or t<0:raise ValueError('Distinct decay rates/nonnegative diagnostic time required')
    ea,ec=math.exp(-a*t),math.exp(-c*t)
    return [initial[0]*ea,initial[1]*ec+b*initial[0]*(ea-ec)/(c-a)]


def runtime_paths(staged_roots, stdlib):
    """Do not expose the shared site directory, CWD, or startup .pth hooks."""
    stdlib=Path(stdlib)
    paths=[str(Path(root)) for root in staged_roots]+[str(stdlib),str(stdlib/'lib-dynload')]
    archive=stdlib.parent/f'python{sys.version_info.major}{sys.version_info.minor}.zip'
    if archive.exists():paths.append(str(archive))
    return paths


class ReadOnlyReuseFinder:
    """Expose only three registered distribution roots, without symlink/copy."""
    def __init__(self, registered):self.registered=registered
    def find_spec(self, fullname, path=None, target=None):
        if path is not None or fullname not in self.registered:return None
        record=self.registered[fullname]
        spec=importlib.machinery.PathFinder.find_spec(fullname,[record['site_root']])
        if spec is None:raise ImportError('Registered reused module missing')
        expected=Path(record['site_root'])
        if not Path(spec.origin).resolve().is_relative_to(expected.resolve()):
            raise ImportError('Read-only reused module escaped its registered site')
        return spec
    def find_distributions(self, context=None):
        canonical=lambda name:re.sub('[-_.]+','-',str(name)).lower()
        wanted=getattr(context,'name',None)
        return [importlib.metadata.Distribution.at(row['dist_info'])
                for name,row in self.registered.items()
                if wanted is None or canonical(name)==canonical(wanted)]


class SolverCallObserver:
    """Record shapes while forwarding the identical solve arguments/result."""
    def __init__(self,module):
        self.module=module;self.records=[];self.states=[];self.outputs=[]
    def __getattr__(self,name):return getattr(self.module,name)
    def diffeqsolve(self,*args,**kwargs):
        state=args[5]
        self.states.append(state)
        solution=self.module.diffeqsolve(*args,**kwargs)
        self.outputs.append(solution.ys)
        self.records.append({'input_is_list':isinstance(state,list),
            'input_shapes':[list(getattr(value,'shape',())) for value in state],
            'output_is_list':isinstance(solution.ys,list),
            'output_shapes':[list(getattr(value,'shape',())) for value in solution.ys]})
        return solution
