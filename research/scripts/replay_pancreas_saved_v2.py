"""Literal XML arithmetic on saved arrays; no production assessor or engine."""
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1/pancreas_model_0_9_6_v1/pancreas_deepa.xml')
PLAN = ROOT/'models/pancreas_native_refinement_protocol_v2.json'
RESULT = ROOT/'results/pancreas_native_refinement_v2.json'
OUTPUT = ROOT/'results/pancreas_saved_replay_v2.json'
NS = {'s': 'http://www.sbml.org/sbml/level3/version2/core', 'm': 'http://www.w3.org/1998/Math/MathML'}
SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def calculate(node, resolve):
    """Restricted literal grammar, with lazy piecewise/and and explicit cn sep."""
    kind = node.tag.rsplit('}', 1)[-1]; children = list(node)
    if kind == 'math':
        assert len(children) == 1; return calculate(children[0], resolve)
    if kind == 'cn':
        if children:
            assert node.get('type') == 'e-notation' and len(children) == 1 and children[0].tag.endswith('}sep')
            return float(node.text.strip()+'e'+children[0].tail.strip())
        return float(node.text.strip())
    if kind == 'ci': return resolve(node.text.strip())
    if kind == 'csymbol':
        assert node.get('definitionURL') == 'http://www.sbml.org/sbml/symbols/time'; return resolve('time')
    if kind == 'piecewise':
        for part in children:
            if part.tag.endswith('}otherwise'): return calculate(part[0], resolve)
            assert part.tag.endswith('}piece') and len(part) == 2
            if calculate(part[1], resolve): return calculate(part[0], resolve)
        raise ValueError('Explicit otherwise required')
    if kind == 'apply':
        op = children[0].tag.rsplit('}', 1)[-1]
        if op == 'and': return all(calculate(x, resolve) for x in children[1:])
        args = [calculate(x, resolve) for x in children[1:]]
        if op == 'plus': return sum(args)
        if op == 'times': return math.prod(args)
        if op == 'minus': return -args[0] if len(args) == 1 else args[0]-args[1]
        if op == 'divide': return args[0]/args[1]
        if op == 'power': return args[0]**args[1]
        if op == 'lt': return args[0] < args[1]
        if op == 'gt': return args[0] > args[1]
        if op == 'geq': return args[0] >= args[1]
    raise ValueError('Unsupported source MathML: '+kind)


def main():
    assert SHA(PLAN) == '54e2c302874d0a6242c6dca1639eab6c512fd690fef4eb1b609d859cc03bc799'
    assert SHA(RESULT) == '30db5c11b833a58566a020799e992f7c1a53dfad49990854e0223db49c286c8b'
    plan = json.loads(PLAN.read_text()); result = json.loads(RESULT.read_text()); assert result['passed']
    authenticated = {}; pending = [plan]
    while pending:
        for name, digest in pending.pop().get('input_sha256', {}).items():
            p = Path(name) if Path(name).is_absolute() else ROOT/name
            assert not p.is_symlink() and SHA(p) == digest, name
            if str(p) not in authenticated and p.suffix == '.json': pending.append(json.loads(p.read_text()))
            authenticated[str(p)] = digest
    assert SHA(SOURCE) == '77abd13a4d776fc3fd27d6be17e02ebc1e7f2f489799209ed5c5874ac6009f52'
    model = ET.parse(SOURCE).getroot().find('s:model', NS)
    species = [s.get('id') for s in model.find('s:listOfSpecies', NS)]
    rates = {r.get('id'): r.find('s:kineticLaw/m:math', NS) for r in model.find('s:listOfReactions', NS)}
    rules = {r.get('variable'): r.find('m:math', NS) for r in model.find('s:listOfRules', NS)}
    assert species == plan['profile']['species'] and list(rates) == plan['profile']['reactions'] and list(rules) == plan['profile']['assignments']
    constants = {p.get('id'): float(p.get('value')) for p in model.find('s:listOfParameters', NS) if p.get('id') not in rules}
    constants.update({c.get('id'): float(c.get('size', 'nan')) for c in model.find('s:listOfCompartments', NS) if c.get('id') not in rules})
    definitions = rates | rules; arrays = {}; maximum = 0.; checked = 0
    for name, item in result['artifacts'].items():
        p = ROOT/name; assert p.stat().st_size == item['bytes'] and SHA(p) == item['sha256']
        if p.suffix != '.npz': continue
        v = np.load(p, allow_pickle=False)['values']; assert v.shape == (19, 66) and np.isfinite(v).all()
        assert np.array_equal(v[:, 0], plan['grid'])
        dose = 10. if p.stem.startswith('input10') else 3.
        assert np.array_equal(v[:, 1+species.index('glc_ext')], np.where(v[:, 0] < 60, 3., dose))
        for row in v:
            environment = dict(constants, sim_glc_ext=dose, time=float(row[0]))
            environment.update(zip(species, map(float, row[1:26]))); active = set()
            def resolve(key):
                if key in environment: return environment[key]
                assert key not in active; active.add(key)
                value = calculate(definitions[key], resolve); assert math.isfinite(value)
                active.remove(key); environment[key] = value; return value
            for offset, items in [(26, rates), (47, rules)]:
                for i, expression in enumerate(items.values()):
                    expected = calculate(expression, resolve); actual = float(row[offset+i])
                    error = abs(actual-expected)/(1e-12+1e-10*max(abs(actual), abs(expected)))
                    assert math.isfinite(error) and error <= 1, (p.name, row[0], offset+i, error)
                    maximum = max(maximum, error); checked += 1
        arrays[p.stem] = v
    assert len(arrays) == 4 and checked == 3040
    convergence = {}
    for condition in plan['conditions']:
        a, b = [arrays[condition+'_'+tol] for tol in ('standard', 'tight')]
        for group, columns in [('state', slice(1, 26)), ('rate', slice(26, 47)), ('assignment', slice(47, 66))]:
            limits = plan['acceptance']; x, y = a[:, columns], b[:, columns]
            error = float(np.max(abs(x-y)/(limits[group+'_atol']+limits[group+'_rtol']*np.maximum(abs(x), abs(y)))))
            assert error <= 1; convergence[condition+'_'+group] = error
    assert not result['supervisor']['owned_descendants_remaining_at_exit']
    for p, digest in authenticated.items(): assert SHA(Path(p)) == digest
    report = {'schema': 'vhcell.pancreas_saved_replay.v2', 'passed': True, 'event': 'E141',
        'producer_sha256': SHA(Path(__file__)), 'protocol_sha256': SHA(PLAN), 'result_sha256': SHA(RESULT),
        'authenticated_inputs': len(authenticated), 'source_scalar_checks': checked,
        'maximum_source_replay_normalized_error': maximum, 'independent_convergence': convergence,
        'scope': 'XML arithmetic on retained states; no production assessor, native engine, source Python function or integration; no experimental validation'}
    with OUTPUT.open('x') as stream: json.dump(report, stream, separators=(',', ':')); stream.write('\n')
    print(json.dumps({'report': str(OUTPUT), 'bytes': OUTPUT.stat().st_size, 'sha256': SHA(OUTPUT)}))


if __name__ == '__main__': main()
