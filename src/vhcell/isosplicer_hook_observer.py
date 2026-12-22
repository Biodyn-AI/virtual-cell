"""Future one-copy source-hook observation, with no native imports or runs.

The factory delegates every accepted hook to the unchanged source method once.
It reads/copies native counts but never assigns them. A future frozen launcher
must authenticate the source, constructed graph/defaults and runtime before
instantiating this class. This file does not authorize gene construction/SSA.
"""
import ast
import ctypes
import hashlib
import math

INT32_MAX = 2**31 - 1


def source_solver_definition(source, expected_sha256):
    """Return the authenticated AST class only; never execute original imports."""
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError('Exact pinned source hook bytes required')
    module = ast.parse(source)
    classes = [node for node in module.body if isinstance(node, ast.ClassDef)]
    imports = [node for node in module.body if isinstance(node, ast.Import)]
    if (len(classes) != 1 or len(module.body) != 3 or len(imports) != 2
            or [(alias.name, alias.asname) for node in imports for alias in node.names] != [('lm', None), ('numpy', 'np')]):
        raise ValueError('Exact import-free selected class context required')
    node = classes[0]
    names = ['__init__', 'restart', 'hookSimulation', 'resolveSplicing', 'updateTranscription', 'getIdx']
    if (node.name != 'SplicingSolver' or node.decorator_list or node.keywords
            or len(node.bases) != 1 or ast.dump(node.bases[0]) != ast.dump(ast.parse('lm.GillespieDSolver', mode='eval').body)
            or any(not isinstance(method, ast.FunctionDef) for method in node.body)
            or [method.name for method in node.body] != names):
        raise ValueError('Exact original six-method native source class required')
    for method in node.body:
        arguments = method.args.posonlyargs + method.args.args + method.args.kwonlyargs
        arguments += [arg for arg in [method.args.vararg, method.args.kwarg] if arg is not None]
        defaults = method.args.defaults + [value for value in method.args.kw_defaults if value is not None]
        if (method.decorator_list or method.returns is not None
                or any(arg.annotation is not None for arg in arguments)
                or any(not isinstance(value, ast.Constant) for value in defaults)):
            raise ValueError('No class-definition-time calls/decorators/annotations permitted')
    return node


def count_envelope(species, initial, S, D, types, rates, reset_targets, horizon, event_cap):
    """Inductive bound for the audited one-gene/mID=1 hook and native graph.

Every enabled mass-action reaction preserves nonnegative counts, as checked
from its dependency/type/consumption columns. Each trial can add at most its
row's largest positive S coefficient. Source hook writes are audited separately:
literal0/1, free-factor overwrites, and at most one increment per isoform/call.
The bound deliberately allows one increment per state per hook. It does not
assume conservation of factors overwritten by the open source hook.
"""
    n, m = len(species), len(types)
    if (not n or len(set(species)) != n or any(not isinstance(name, str) for name in species)
            or len(initial) != n or len(S) != n or len(D) != n or len(rates) != m or not m
            or type(horizon) is not int or not 0 < horizon <= 1000
            or type(event_cap) is not int or event_cap <= 0):
        raise ValueError('Explicit supported graph/count/time bounds required')
    if any(type(v) is not int or not 0 <= v <= INT32_MAX for v in initial):
        raise ValueError('Initial counts must fit the signed stored-count envelope')
    if any(len(row) != m or any(type(v) is not int for v in row) for row in S):
        raise ValueError('Integer species-major stoichiometry required')
    if any(len(row) != m or any(type(v) is not int or v not in [0, 1] for v in row) for row in D):
        raise ValueError('Binary species-major mass-action dependencies required')
    if any(type(rate) not in [int, float] or not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError('Finite nonnegative native rates required')
    for r, kind in enumerate(types):
        if type(kind) is not int or kind not in [0, 1, 2, 3]:
            raise ValueError('Only native zero/first/hetero-second/self-second mass action supported')
        if sum(row[r] for row in D) != {0: 0, 1: 1, 2: 2, 3: 1}[kind]:
            raise ValueError('Native dependency/type mismatch')
        for j in range(n):
            consumption_limit = 2 if kind == 3 else 1
            if S[j][r] < 0 and (not D[j][r] or -S[j][r] > consumption_limit):
                raise ValueError('Reaction can consume more than its enabling reactants')
    if 'DA' not in species or 'DB' not in species:
        raise ValueError('Source dummy pair needed to exclude absorbing horizon fill')
    da, db = species.index('DA'), species.index('DB')
    dummy = [r for r in range(m) if S[da][r] or S[db][r]]
    if (len(dummy) != 2 or initial[da] != 1000 or initial[db] != 1000
            or any(S[da][r] + S[db][r] != 0 for r in range(m))
            or sorted((S[da][r], S[db][r]) for r in dummy) != [(-1, 1), (1, -1)]
            or any(types[r] != 1 or rates[r] != 10. for r in dummy)
            or any(D[da][r] != int(S[da][r] == -1) or D[db][r] != int(S[db][r] == -1) for r in dummy)):
        raise ValueError('Exact closed positive-propensity DA/DB source subsystem required')
    if any(name not in species or name in ['DA', 'DB'] or type(value) is not int
           or not 0 <= value <= INT32_MAX for name, value in reset_targets.items()):
        raise ValueError('Audited free-factor reset names/counts required')
    # The enabled-hook initialization sets nextHookTime=hookInterval, so the
    # registered thresholds are1,2,... . Even allowing the native1e-9 comparison
    # tolerance, horizon+1 calls is a safe loose bound; retain one extra spare.
    hook_cap = horizon + 2
    upper = [max(initial[j], 1, reset_targets.get(name, 0))
             + event_cap * max(0, max(S[j])) + hook_cap for j, name in enumerate(species)]
    if any(bound > INT32_MAX for bound in upper):
        raise ValueError('Event/hook envelope does not fit signed stored int32')
    return {'species': list(species), 'upper_bounds': upper, 'event_cap': event_cap,
            'source_horizon': horizon, 'hook_interval': 1., 'hook_count_cap': hook_cap,
            'dummy_graph_proven': True, 'dummy_total': 2000, 'dummy_propensity': 20000.,
            'all_bounds_fit_signed_int32': True,
            'conditional_scope': 'One gene/mID1; exact audited source hook writes no DA/DB and at most one increment per isoform per callback. Free-factor resets are open.'}


def observed_solver_class(source_class, np, species, upper_bounds, reset_targets, horizon):
    """Build a class only. Actual source initialization is a separately gated call."""
    if any(name in vars(source_class) for name in ['onBeginTrajectory', 'onEndTrajectory']):
        raise ValueError('Source boundary overrides are outside the audited default-zero contract')
    if (len(species) != len(upper_bounds) or len(set(species)) != len(species)
            or type(horizon) is not int or not 0 < horizon <= 1000):
        raise ValueError('One count bound per unique source species required')
    for upper in upper_bounds:
        if type(upper) is not int or not 0 <= upper <= INT32_MAX:
            raise ValueError('Signed int32 bounds required')
    if any(name not in species or name in ['DA', 'DB'] or type(target) is not int
           or not 0 <= target <= upper_bounds[species.index(name)] for name, target in reset_targets.items()):
        raise ValueError('Only audited free-factor reset reporters allowed')

    class Observed(source_class):
        def __init__(self, *args, **kwargs):
            self.observation = {'begin_calls': 0, 'end_calls': 0, 'hooks': [], 'error': None}
            super().__init__(*args, **kwargs)
            if self.pmap != species or len(self.genes) != 1 or next(iter(self.genes.values()))['mID'] != 1:
                raise ValueError('Exact species order and one gene/one transcript copy required')
            gene_id, gene = next(iter(self.genes.items()))
            counters = ['m_' + gene_id + '_' + ''.join(isoform) for isoform in gene['isoforms']]
            if not counters or len(counters) != len(set(counters)) or any(name not in species for name in counters):
                raise ValueError('Each source isoform must own one distinct existing mRNA counter')

        def _snapshot(self):
            first, second = self.getSpeciesCountView(), self.getSpeciesCountView()
            valid = lambda view: (isinstance(view, np.ndarray) and view.shape == (len(species),)
                and view.dtype == np.dtype(np.uintc) and view.dtype.itemsize == ctypes.sizeof(ctypes.c_uint)
                and view.flags.writeable and not view.flags.owndata)
            if not valid(first) or not valid(second) or not np.shares_memory(first, second):
                raise ValueError('Borrowed unsigned native count-view contract failed')
            counts = first.copy().tolist()
            if any(not 0 <= count <= upper for count, upper in zip(counts, upper_bounds)):
                self.observation['invalid_counts_in_callback'] = counts
                raise ValueError('Count escaped graph-proved signed int32 envelope')
            if counts[species.index('DA')] + counts[species.index('DB')] != 2000:
                self.observation['invalid_counts_in_callback'] = counts
                raise ValueError('Native/source hook changed the closed dummy total2000')
            return counts

        def onBeginTrajectory(self):
            self.observation['begin_calls'] += 1
            try:
                self.observation['begin_counts'] = self._snapshot()
            except Exception as error:
                self.observation['error'] = str(error)
                raise
            return 0  # Unchanged verified native CMESolver boundary default.

        def hookSimulation(self, when):
            try:
                time = float(when)
                hooks = self.observation['hooks']
                if (not math.isfinite(time) or not 0 <= time < horizon
                        or len(hooks) >= horizon + 2 or (hooks and time <= hooks[-1]['time'])):
                    raise ValueError('Bounded increasing native hook time required')
                if not hooks and time >= 1.9:
                    raise ValueError('First source hook must enter its own restart branch')
                entry = {'time': time, 'before': self._snapshot(), 'source_return': None}
                hooks.append(entry)  # Retain pre-call evidence if the source raises.
                returned = source_class.hookSimulation(self, when)
                entry['after'] = self._snapshot()
                entry['source_restart_branch_entered'] = time < 1.9
                # Copy only the three scalar source progress fields; retain no
                # gene dictionary references or borrowed native views.
                entry['trsc_states_after'] = {}
                for gene_id, gene in self.genes.items():
                    state = gene['trscStates']['1']
                    if (type(state['position']) is not int or state['position'] < 0
                            or state['lastSite'] is not None and not isinstance(state['lastSite'], str)
                            or state['lastTrscPos'] is not None and type(state['lastTrscPos']) is not int):
                        raise ValueError('Source transcription progress is outside the audited scalar contract')
                    entry['trsc_states_after'][gene_id] = {'1': {name: state[name]
                        for name in ['position', 'lastSite', 'lastTrscPos']}}
                entry['source_return'] = returned if type(returned) is int else repr(returned)[:100]
                entry['open_factor_changes'] = {name: {'before': entry['before'][species.index(name)],
                    'after': entry['after'][species.index(name)], 'source_reset_target': target}
                    for name, target in reset_targets.items()
                    if entry['before'][species.index(name)] != entry['after'][species.index(name)]}
                if type(returned) is not int or returned != 1:
                    raise ValueError('Unchanged source hook must return exactly1; no refresh substitution')
                return returned
            except Exception as error:
                self.observation['error'] = str(error)
                raise

        def onEndTrajectory(self):
            self.observation['end_calls'] += 1
            try:
                self.observation['end_counts'] = self._snapshot()
            except Exception as error:
                self.observation['error'] = str(error)
                raise
            return 0  # No source onEnd override exists in the authenticated class.

    return Observed


def require_completed_horizon(times, report, certificate):
    """A return/end callback or cap metadata cannot prove horizon completion.

The constant positive dummy propensity excludes the native absorbing-state
branch that would otherwise fill the output grid to maxTime without events.
Native step-limit exit instead appends its actual early time. Interval1 and an
integer horizon make the required stored grid exactly representable.
"""
    horizon = certificate['source_horizon']
    hooks = report.get('hooks', [])
    if (certificate.get('dummy_graph_proven') is not True or certificate.get('dummy_propensity') != 20000.
            or times != list(range(horizon + 1)) or report.get('begin_calls') != 1
            or report.get('end_calls') != 1 or report.get('error') is not None
            or not hooks or len(hooks) > certificate['hook_count_cap']
            or any(row.get('source_return') != 1 for row in hooks)):
        raise ValueError('Complete source horizon not proven; step-limited/failed output is not success')
    return {'completed_source_horizon': horizon, 'configured_event_cap': certificate['event_cap'],
            'exact_event_count_exported': False, 'open_factor_resets_are_not_conservation': True}
