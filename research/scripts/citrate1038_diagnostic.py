"""Bound any single attenuation of the issued 1038 changes towards 543."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import citrate1038 as model
from scripts.systems_citrate_auxiliary_test import checked, record, old
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

PLAN = 'd438b16f0ae5ded6e3ce5d1da612d106b15e9f4342edba672a2d093639828544'
PROTO = 'docs/citrate1038_diagnostic.md'


def reduction(start, end):
    """Right derivative of loss reduction, including the cusp at zero error."""
    delta = end-start
    return -.5*np.where(start == 0., abs(delta), np.sign(start)*delta).sum(axis=1)


def bound(d, start, end, W, previous):
    slope = W @ old.average(d, reduction(start, end))
    anchor = W @ old.average(d, .5*abs(start).sum(1))
    # A supporting line to concave gain bounds all attenuation choices, including doing nothing.
    cap = previous-anchor+np.maximum(0., slope)
    actual = previous-W @ old.average(d, .5*abs(end).sum(1))
    require(np.all(actual <= cap+1.e-12), 'Contradictory upper bound')
    return slope, cap


def summary(values, n, freq):
    iv = {str(k):old.intervals(values[n+1:n+1+k], None) for k in (16384, 65536)}
    if len(freq):
        iv['exact'] = old.intervals(values[-len(freq):], freq)
    return dict(point=values[0], omissions=values[1:n+1].tolist(), intervals=iv)


def run(root, pin):
    require(digest(REPO/PROTO) == PLAN, 'Changed diagnostic')
    scores = root/'scores'
    manifest = record(scores/'assessment.json', pin)
    require(manifest['study'] == 1038 and manifest['plan'] == model.PLAN, 'Wrong study')
    sites = {}
    for site in SITES:
        info = manifest['panels'][site]
        n = info['donors']
        W, freq = old.sampling.schedule(n)
        with np.load(checked(root/(site+'_old.npz'), info['history'])) as f:
            d, previous = f['d'], f['earlier']
        with np.load(checked(scores/(site+'_new.npz'), info['file'])) as f:
            names = f['names'].tolist()
            errors = f['err']
        start = errors[:, names.index('redistribute/diagonal')]
        sites[site] = {}
        for key in model.NAMES:
            slope, cap = bound(d, start, errors[:, names.index(key)], W, previous)
            sites[site][key] = dict(slope=summary(slope, n, freq), cap=summary(cap, n, freq))
    path = root/'attenuation.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN, assessment=pin, script=digest(Path(__file__)), sites=sites),
                  out, indent=2, allow_nan=False)
    print(digest(path))


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), sys.argv[2])
