"""Paired contribution of the adapted network to each marker and the full panel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_confirmation_replay import GRID, intervals


def differences(candidate, refit, y):
    """Positive values favor the version incorporating the additional network."""
    truth = y[..., None] <= GRID[:-1]
    widths = np.diff(np.log1p(GRID))
    a = candidate.astype(float) - truth
    b = refit.astype(float) - truth
    return (((b-a)*(b+a)) @ widths).mean(axis=0)


def paired(gains, markers, groups):
    n = len(gains)
    groups = np.asarray(groups)
    all_scores = np.column_stack((gains.mean(1), gains))
    counts = np.random.default_rng(209).multinomial(n, [1/n]*n, 65536)
    distribution = counts @ all_scores / n
    report = {}
    for key, delta, draws in zip(['overall', *markers], all_scores.T, distribution.T, strict=True):
        report[key] = dict(gain=float(delta.mean()), wins=int((delta > 0).sum()),
                           leave_group_out=[float(delta[groups != k].mean()) for k in sorted(set(groups))],
                           **intervals(draws))
    return report


def analyze(root, site):
    manifest = json.loads((root/(site+'.json')).read_bytes())['donors']
    rows, pools = [], []
    for key in sorted(manifest):
        filename = key+'.npz'
        with np.load(root/'depth_predictions'/filename) as z, np.load(root/'outcomes'/filename) as obs:
            np.testing.assert_array_equal(z['ids'], obs['ids'])
            digest = hashlib.sha256((root/'calibration'/filename).read_bytes()).hexdigest()
            if z['source'] != digest or z['names'].tolist() != ['adapted','shared_only','depth_corrected']:
                raise ValueError('Incorrect bank or model order')
            _, refit, candidate = z['cdf']
            rows.append(differences(candidate, refit, obs['y']))
            pools.append(manifest[key]['pool'])
    return dict(donors=sorted(manifest), pools=pools, donor_gains=np.asarray(rows).tolist(),
                paired=paired(np.asarray(rows), TARGETS, pools))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    signed = json.loads((args.root/'authorized.json').read_bytes())['verified']
    if not any(stage['stage']=='depth_numbers' for stage in signed):
        raise ValueError('Missing signed network forecasts')
    sites = {s: analyze(args.root, s) for s in ('Oxford','Cambridge')}
    report = dict(contrast='shared_only minus depth_corrected', markers=TARGETS,
                  seed=209, draws=65536, sites=sites)
    raw = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output.exists():
        assert args.output.read_text() == raw
    else:
        args.output.write_text(raw)
