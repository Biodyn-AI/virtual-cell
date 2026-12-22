"""Exploratory distinction between diffuse hazard and strong immediate split cues."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

from scripts import division1077_transfer_score as prior
from scripts import division1132 as model


def candidates(p, q, rate, group):
    variance = p*(1-p)
    susceptibility = variance*np.exp(-p/.1)
    disagreement = logit(p.clip(1.e-7, 1-1.e-7))-logit(q.clip(1.e-7, 1-1.e-7))
    tilt = .15*variance*np.clip(disagreement, -1, 1)

    def discount(risk, weight):
        gap = np.bincount(group, weights=risk-2*rate)
        factor = np.clip(gap/(.5+np.bincount(group, weights=weight)), 0, .6)
        return factor[group]*weight

    pressure = discount(p, susceptibility)
    return dict(background=p-pressure, tilt=p+tilt, opposite=p-pressure-tilt,
                flat=p-.3*susceptibility, all_risk=p-discount(p, variance),
                additional=p-discount(.5*(p+q), susceptibility)+tilt,
                protected=p-pressure+tilt)


def issue(root):
    (root/'background').mkdir()
    for site in model.SITES:
        packet = prior.b.load(root/'priority'/f'{site}.npz')
        marker = prior.m.packet(site, prior.t.OUT, prior.RELEASE)
        for k in ('field', 'key'):
            np.testing.assert_array_equal(marker[k], packet[k])
        pred = dict(zip(packet['names'].tolist(), packet['pred'].T, strict=True))
        images = np.column_stack([packet['field'], packet['x'][:, 0]])
        _, group = np.unique(images, axis=0, return_inverse=True)
        p = marker['pred'][:, -1]
        forecast = candidates(p, pred['forward'], packet['x'][:, 10], group)
        assert not pred.keys() & forecast.keys()
        pred.update(forecast)
        packet.update(names=list(pred), pred=np.column_stack(list(pred.values())))
        with (root/'background'/f'{site}.npz').open('xb') as f:
            np.savez(f, **packet)


if __name__ == '__main__':
    issue(Path(sys.argv[1]))
