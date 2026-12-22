"""1128 estimator variants and development on previously exposed 1116 studies."""
from pathlib import Path
import sys
import numpy as np
import torch

from scripts.protein1128 import Attention, base, net, checked, read

TRAIN = '2525f0ff73e4216b445c363ccc4cdd2e77ba122ddf86817107a7474978edc3f1'
LOCAL = '33572e4aeeb2d35d51109e8fd4ec77a6baf8259137659973169abaa4f7822601'
CONTROLS = 21


def compare(methods, counts, n):
    """Report each method and the pre-existing two-method comparator field."""
    names = list(methods)
    prediction = np.stack(list(methods.values()))
    if prediction.shape != (len(names), len(counts), 6) or not np.isfinite(prediction).all():
        raise ValueError('Invalid prediction dimensions or values')
    errors = (prediction - base.percentile(counts)).transpose(2, 0, 1)
    gram = errors @ errors.transpose(0, 2, 1) / len(counts)
    single = gram.diagonal(axis1=1, axis2=2).T
    left, right = np.triu_indices(n, 1)
    labels = names[:n]
    losses = [single[:n]]
    for k in range(1, 10):
        w = k / 10
        labels.extend(f'{k}0% {names[i]} + {10-k}0% {names[j]}' for i, j in zip(left, right))
        losses.append(w*w*single[left] + (1-w)**2*single[right] + 2*w*(1-w)*gram[:, left, right].T)
    return labels + names[n:], np.vstack([*losses, single[n:]])


def batches(audit, programs):
    for site in programs:
        for draw in range(4):
            keys = [k for k in audit if k.startswith(site) and audit[k]['draws'] > draw]
            if keys:
                yield site, draw, keys


def load(out):
    manifest = read(checked(out / 'trained.json', TRAIN))
    checked(Path('scripts/protein1128.py'), manifest['code'])
    networks = {}
    for seed in net.SEEDS:
        model = Attention(net.Recover())
        name = f'attention{seed}.npz'
        with np.load(checked(out / name, manifest['files'][name])) as f:
            model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
        networks[seed] = model.eval()
    return networks


def variants(networks, references, queries):
    routine = base.old.graph.old
    ref = torch.as_tensor(references, dtype=torch.float32)
    panel, lengths = routine.visible(ref, queries)
    forecasts = []
    for seed, model in networks.items():
        tuned, _ = routine.adapt(model, ref, seed, False)
        variants = [model, tuned, model.backbone, tuned.backbone]
        forecasts.append([routine.predict(m, panel, ref, lengths) for m in variants])
    return np.mean(forecasts, 0).reshape(4, len(ref), 768, 6)


def candidates(controls, estimates):
    raw, adapted, bare, tuned = estimates
    mean = .5 * (raw + adapted)
    # Compare rehearsal with the new reference attention and with its residual disabled.
    return dict(attention=raw, rehearsal=adapted, base1128=bare, tuned1128=tuned,
                average=mean, fallback=.5 * (mean + controls['local1116']),
                conservative=.5 * (mean + controls['all1076']))


def dev(prior, out):
    manifest = read(checked(prior / 'local.json', LOCAL))
    issued = read(checked(prior / 'issued.json', manifest['issued']))
    audit = read(checked(prior / 'samples.json', issued['samples']))['audit']
    networks = load(out)
    packets = {}
    with np.load(checked(prior / 'visible.npz', audit['visible.npz'])) as visible, \
            np.load(checked(prior / 'predictions.npz', issued['predictions'])) as pred, \
            np.load(checked(prior / 'local.npz', manifest['local'])) as local, \
            np.load(checked(prior / 'hidden.npz', audit['hidden.npz'])) as hidden:
        for site, draw, keys in batches(audit, base.STUDIES):
            refs = np.stack([visible[k + '_reference'][draw] for k in keys])
            queries = [visible[k + '_query'][draw] for k in keys]
            est = variants(networks, refs, queries)
            for i, k in enumerate(keys):
                key = f'{k}_{draw}'
                field = dict(zip(issued['names'], pred[key], strict=True), local1116=local[key])
                extra = candidates(field, est[:, i])
                methods = field | extra
                labels, packets[key] = compare(methods, hidden[k][draw], CONTROLS)
            print(site, draw, flush=True)
    with (out / 'dev.npz').open('xb') as f:
        np.savez_compressed(f, labels=labels, **packets)
    for site in base.STUDIES:
        avg = np.mean([x for k, x in packets.items() if k.startswith(site)], axis=(0, 2))
        comparator = avg[:-len(extra)].min()
        print(site, labels[np.argmin(avg[:-len(extra)])], comparator)
        for k in list(field)[11:] + list(extra):
            print(k, round(100 * (1 - avg[labels.index(k)] / comparator), 4))


if __name__ == '__main__':
    torch.set_num_threads(1)
    dev(*map(Path, sys.argv[1:]))
