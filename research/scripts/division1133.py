"""Conserve the previous expected number of splits while changing cell priorities."""
from pathlib import Path
import sys

import numpy as np
from scripts import division1077_transfer_score as prior
from scripts import division1132 as model


def redistribute(base, delta, group):
    # Project separately in every image. Sorting avoids a scan through the
    # whole recording collection on each small constrained optimization.
    p = np.empty_like(base)
    order = np.argsort(group, kind='stable')
    for idx in np.split(order, np.flatnonzero(np.diff(group[order]))+1):
        z = base[idx] + delta[idx] - delta[idx].mean()
        total = base[idx].sum()
        if z.min() < 0 or z.max() > 1:
            lo, hi = -z.max(), 1-z.min()
            for _ in range(48):
                mid = (lo+hi)/2
                if np.clip(z+mid, 0, 1).sum() < total:
                    lo = mid
                else:
                    hi = mid
            z = np.clip(z+hi, 0, 1)
        p[idx] = z
    return p


def update(root, site):
    packet = prior.b.load(root/f'{site}.npz')
    fixed = prior.m.packet(site, prior.t.OUT, prior.RELEASE)
    for k in ('field', 'key'):
        np.testing.assert_array_equal(packet[k], fixed[k])
    np.testing.assert_array_equal(packet['x'][:, 0], fixed['hour'])
    images = np.column_stack([packet['field'], fixed['hour']])
    _, group = np.unique(images, axis=0, return_inverse=True)
    base = fixed['pred'][:, -1]
    pred = dict(zip(packet['names'].tolist(), packet['pred'].T, strict=True))
    delta = pred['forward']-base
    change = np.bincount(group, weights=delta)/np.bincount(group)
    controls = dict(raw=base+.25*delta, half=base+.5*delta,
                    mean=np.clip(base+.25*change[group], 0, 1))
    replacements = {f'center_{name}': redistribute(base, .25*(x-base), group)
                    for name, x in pred.items() if name != 'forward'}
    replacements['center_half'] = redistribute(base, .5*delta, group)
    replacements['prioritize'] = redistribute(base, .25*delta, group)
    drift = max(abs(np.bincount(group, weights=x-base)).max() for x in replacements.values())
    assert drift < 1.e-10
    print(site, 'images', len(change), 'largest drift', drift, flush=True)
    combined = {**pred, **controls, **replacements}
    packet.update(pred=np.column_stack(list(combined.values())), names=list(combined), drift=drift)
    with (root/'priority'/f'{site}.npz').open('xb') as f:
        np.savez(f, **packet)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    (root/'priority').mkdir()
    for site in model.SITES:
        update(root, site)
