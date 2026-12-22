"""Issue all registered 1128 forecasts without reading hidden query channels."""
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import protein1128_transfer as transfer
from scripts.protein1128_prepare import PLAN, STUDIES, sha, checked, read, write

SAMPLES = '4faecb36790d5a18142cd6851b3bc3d08ba33a0b60ae4aae4e4b9feed54810b1'


def freeze(prior, out):
    checked(Path('docs/protein1128_plan.md'), PLAN)
    samples = read(checked(out / 'samples.json', SAMPLES))
    if samples['plan'] != PLAN:
        raise ValueError('Unregistered inputs')
    audit = samples['audit']
    models, issued = transfer.load(prior, out)
    forecasts, names = {}, []
    with np.load(checked(out / 'visible.npz', audit['visible.npz'])) as visible:
        for site, draw, keys in transfer.issue.batches(audit, STUDIES):
            refs = np.stack([visible[k + '_reference'][draw] for k in keys])
            queries = [visible[k + '_query'][draw] for k in keys]
            for k, methods in zip(keys, transfer.forecast(models, refs, queries), strict=True):
                if not names:
                    names = list(methods)
                if list(methods) != names or names[:21] != issued['names'] + ['local1116']:
                    raise ValueError('Changed controls')
                values = np.stack(list(methods.values()))
                if not np.isfinite(values).all() or values.shape != (len(names), 768, 6):
                    raise ValueError('Invalid prediction dimensions or values')
                forecasts[f'{k}_{draw}'] = values
            print('Issued', site, draw, flush=True)
    file = out / 'predictions.npz'
    with file.open('xb') as f:
        np.savez(f, **forecasts)
    sources = {str(f): sha(f) for f in sorted(Path('scripts').glob('protein1128*.py'))}
    print(write(out / 'issued.json', dict(plan=PLAN, code=sources, training=transfer.issue.TRAIN,
                local=transfer.issue.LOCAL, samples=SAMPLES, nominee='fallback', blocks=list(forecasts),
                names=names, predictions=sha(file))))


if __name__ == '__main__':
    torch.set_num_threads(1)
    freeze(*map(Path, sys.argv[1:]))
