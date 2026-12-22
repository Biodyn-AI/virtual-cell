"""Issue feedback-bounded MCF10A trajectories without response measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cell_bridge import ISSUE
from scripts.systems_cell_issue import digest, read_native, REPO
from vhcell.systems_cell import CLOCKS, MODES, simulate
from vhcell.systems_feedback import bounded_circuit
from vhcell.systems_regulation import load_evidence

PLAN = '91b2e239700ab3db5c0515a9aa25a63e23df5cc7bd42f7248bc49b446772e327'
FILES = ('docs/repeat_systems_feedback_plan.md','src/vhcell/systems_feedback.py',
         'scripts/systems_feedback_issue.py','tests/test_systems_feedback.py',
         'tests/test_systems_feedback_issue.py','scripts/systems_cell_bridge.py')
SCALES = {'tiny8':1.e-8, 'tiny12':1.e-12}


def variant(evidence, times, drivers, name):
    mode = 'full' if name in (*SCALES,'half_step') else name
    net, bounds = bounded_circuit(evidence,mode)
    driver = drivers['standard' if name=='standard' else 'tight'].copy()
    driver[:,1:] *= SCALES.get(name,1.)
    # Permutations are applied before computing the bounds.
    if mode in ('shuffle_targets','shuffle_signals','global_cap'):
        mode = 'full'
    return net, bounds, simulate(net,times,driver,mode,max_step=.5 if name=='half_step' else 1.)


def issue(prior,folder):
    previous = prior/'issued/issued.json'
    if digest(previous)!=ISSUE or digest(REPO/FILES[0])!=PLAN:
        raise ValueError('Unrecognized model or plan')
    receipt = json.loads(previous.read_bytes())
    code = {name:digest(REPO/name) for name in FILES}
    code.update(receipt['code'])
    if any(digest(REPO/name)!=pin for name,pin in code.items()):
        raise ValueError('Source mismatch')
    drivers = read_native(prior/'sources', REPO/'results')
    ev = load_evidence(prior/'sources', REPO/'results/human_mature_rna_chase_fit.json.gz')
    out = folder/'issued'
    out.mkdir()
    report = dict(code=code,prior=ISSUE,minutes=CLOCKS,modes={},files={})
    for name in (*MODES,'global_cap','half_step',*SCALES):
        net,bounds,prediction = variant(ev,CLOCKS,drivers,name)
        if name=='full':
            reference = prediction
        changes,peaks,gaps = {},{},{}
        for key,v in prediction.items():
            baseline = 1 if key=='allocation' else 0
            changes[key] = int((abs(v-baseline).max(axis=0)>.001).sum())
            peaks[key] = float(abs(v-baseline).max())
            gaps[key] = float(abs(v-reference[key]).max())
        if name=='zero' and max(peaks.values())!=0:
            raise ArithmeticError('Unstimulated response')
        if name in SCALES and max(peaks.values())>1.e3*SCALES[name]:
            raise ArithmeticError('Excessive amplification of infinitesimal inputs')
        path = out/(name+'.npz')
        with path.open('xb') as f:
            np.savez(f, genes=net.genes, nodes=net.nodes, minutes=CLOCKS, **prediction)
        with np.load(path) as check:
            for k,v in prediction.items():
                np.testing.assert_array_equal(v,check[k])
        report['files'][path.name] = digest(path)
        report['modes'][name] = dict(bounds=bounds,changed=changes,peaks=peaks,max_delta=gaps)
        print(name,changes,peaks['rna'],peaks['protein'],flush=True)
    assert all(digest(REPO/k)==v for k,v in code.items())
    with (out/'issued.json').open('x') as f:
        json.dump(report, f, allow_nan=False,indent=2)
    print('Issued',digest(out/'issued.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    issue(args.prior,args.folder)
