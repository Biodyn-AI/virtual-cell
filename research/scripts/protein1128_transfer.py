"""1128. Cross-fit the attention model and earlier controls on paired cells."""
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import protein1128_issue as issue
from scripts.protein1128 import base, read, checked, backbones
from scripts.protein1116_local import offsets as prior_offsets, solve as prior_solve, split

SHIFTS = ['constant', 'ridge', 'rbf4', 'extra8', 'boost', 'old1076', 'all1076',
          'unadapted1076', 'local_transfer', 'full_correction', 'rehearsal', 'tuned1128']
PENALTIES = (.25, 1., 4.)


def offsets(methods):
    return np.stack([methods[k] - methods['average'] for k in SHIFTS], axis=2)


def solve(x, residual, penalty):
    # Reuse the hierarchical ridge estimator with shared and marker-specific slopes.
    return prior_solve(x / np.sqrt(penalty), residual / np.sqrt(penalty))


def calibrate(models, refs, queries):
    back, attention, fits = models
    design, prior, truth, anchors, corrected = [], [], [], [], []
    for fold in range(4):
        paired, visible = [], []
        for j, (r, q) in enumerate(zip(refs, queries, strict=True)):
            keep, held = split(fold, j)
            paired.append(r[keep])
            visible.append(np.vstack([r[held, :5], q[:736]]))
            truth.append(base.percentile(r[held, 5:]))
        neural = base.direct(back, np.stack(paired), visible)
        new = issue.variants(attention, np.stack(paired), visible)
        for j, ref in enumerate(paired):
            fitted = base.predict(fits, ref, visible[j], neural[:, j])
            raw, adapted, _, tuned = new[:, j]
            fitted.update(average=.5 * (raw + adapted), rehearsal=adapted, tuned1128=tuned)
            fitted = {k: v[:32] - v[:32].mean(0) + .5 for k, v in fitted.items()}
            design.append(offsets(fitted))
            prior.append(prior_offsets(fitted))
            anchors.append(fitted['average'])
            corrected.append(fitted['corrected1116'])
    old = prior_solve(np.vstack(prior), np.vstack(truth) - np.vstack(corrected))
    coefs = [solve(np.vstack(design), np.vstack(truth) - np.vstack(anchors), p) for p in PENALTIES]
    return old, coefs


def adjust(anchor, x, beta):
    return base.project(anchor + np.einsum('nmd,md->nm', x, beta))


def forecast(models, refs, queries):
    back, attention, fits = models
    historical, coefs = calibrate(models, refs, queries)
    neural = base.direct(back, refs, queries)
    new = issue.variants(attention, refs, queries)
    for i, ref in enumerate(refs):
        methods = base.predict(fits, ref, queries[i], neural[:, i])
        methods['local1116'] = adjust(methods['corrected1116'], prior_offsets(methods), historical)
        methods.update(issue.candidates(methods, new[:, i]))
        x = offsets(methods)
        for p, beta in zip(PENALTIES, coefs, strict=True):
            methods[f'local{p}'] = adjust(methods['average'], x, beta)
        methods['pool'] = .5 * (methods['local1.0'] + methods['local1116'])
        methods['shrink'] = .5 + .95 * (methods['pool'] - .5)
        yield methods


def load(prior, out):
    manifest = read(checked(prior / 'local.json', issue.LOCAL))
    issued = read(checked(prior / 'issued.json', manifest['issued']))
    checked(prior / 'trained.json', issued['training'])
    return (backbones(), issue.load(out), base.load_fits(prior)), issued


def develop(prior, out):
    models, issued = load(prior, out)
    audit = read(checked(prior / 'samples.json', issued['samples']))['audit']
    packets, forecasts = {}, {}
    with np.load(checked(prior / 'visible.npz', audit['visible.npz'])) as visible, \
            np.load(checked(prior / 'predictions.npz', issued['predictions'])) as pred, \
            np.load(checked(prior / 'local.npz', read(prior / 'local.json')['local'])) as local, \
            np.load(checked(prior / 'hidden.npz', audit['hidden.npz'])) as hidden:
        for site, draw, keys in issue.batches(audit, base.STUDIES):
            refs = np.stack([visible[k + '_reference'][draw] for k in keys])
            queries = [visible[k + '_query'][draw] for k in keys]
            for k, methods in zip(keys, forecast(models, refs, queries), strict=True):
                key = f'{k}_{draw}'
                forecasts[key] = np.stack(list(methods.values()))
                np.testing.assert_allclose(forecasts[key][:20], pred[key], atol=1e-7)
                np.testing.assert_allclose(methods['local1116'], local[key], atol=1e-7)
                labels, packets[key] = issue.compare(methods, hidden[k][draw], issue.CONTROLS)
            print(site, draw, flush=True)
    with (out / 'replay.npz').open('xb') as f:
        np.savez_compressed(f, names=list(methods), **forecasts)
    with (out / 'replay_losses.npz').open('xb') as f:
        np.savez_compressed(f, labels=labels, **packets)
    for site in base.STUDIES:
        avg = np.mean([x for k, x in packets.items() if k.startswith(site)], axis=(0, 2))
        comparator = avg[:1911].min()
        print(site, labels[np.argmin(avg[:1911])], comparator)
        for k in list(methods)[19:]:
            print(k, round(100 * (1 - avg[labels.index(k)] / comparator), 4))


if __name__ == '__main__':
    torch.set_num_threads(1)
    develop(*map(Path, sys.argv[1:]))
