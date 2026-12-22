"""1128 exploratory transfer. Learn shared and marker slopes outside each program."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from scripts import protein1128_transfer as transfer
from scripts.protein1128_prepare import checked, read, write, sha, STUDIES
from scripts.protein1128_score import FIELD, compare

ISSUED = '5664bb038730f4ba804542d0280342416bf22e5941a8acdf62cabc139290c033'
REPLAY = '9b93791c8ffa1e5c84a9e1a77930fc9595ae992329495d9dc3d9f843a641cafe'
PLAN = '0be9b3bf2f494bc956c73ce3617de9310cf846a19a82b6fa2c4ad55aa3dbd212'


def weights(keys):
    counts = Counter(k.split('_')[0] for k in keys)
    return {k: 1 / (len(counts) * counts[k.split('_')[0]]) for k in keys}


def fit(sources, held):
    training = [sources[k] for k in sources if k != held]
    x, y = zip(*training, strict=True)
    return transfer.solve(np.vstack(x), np.vstack(y), 1.)


def collect(prior, out):
    frozen = read(checked(out / 'issued.json', ISSUED))
    local = read(checked(prior / 'local.json', transfer.issue.LOCAL))
    old = read(checked(prior / 'issued.json', local['issued']))
    names = frozen['names']
    features = names[:21] + ['attention', 'rehearsal', 'base1128', 'tuned1128']
    details, sources = {}, {}
    pairs = [(prior, old, transfer.base.STUDIES, 'replay.npz', REPLAY),
             (out, frozen, STUDIES, 'predictions.npz', frozen['predictions'])]
    for root, receipt, programs, name, pin in pairs:
        audit = read(checked(root / 'samples.json', receipt['samples']))['audit']
        with np.load(checked(out / name, pin)) as forecast, \
                np.load(checked(root / 'hidden.npz', audit['hidden.npz'])) as hidden:
            if 'names' in forecast and forecast['names'].tolist() != names:
                raise ValueError('Different model order')
            for program in programs:
                draws = [k for k in forecast if k.startswith(program)]
                x, y = [], []
                details[program] = {}
                for key, w in weights(draws).items():
                    table, draw = key.split('_')
                    counts = hidden[table][int(draw)]
                    methods = dict(zip(names, forecast[key], strict=True))
                    anchor = methods['fallback']
                    offsets = np.stack([methods[k] - anchor for k in features], axis=2)
                    x.append(np.sqrt(w) * offsets)
                    y.append(np.sqrt(w) * (transfer.base.percentile(counts) - anchor))
                    details[program][key] = w, methods, counts, offsets
                sources[program] = np.vstack(x), np.vstack(y)
    return details, sources, features


def study(prior, out):
    checked(Path('docs/protein1128_secondary.md'), PLAN)
    details, sources, features = collect(prior, out)
    forecasts, reports = {}, {}
    for site, blocks in details.items():
        beta = fit(sources, site)
        forecasts[site + '_coefficients'] = beta
        errors = []
        for key, (w, methods, counts, offsets) in blocks.items():
            forecasts[key] = transfer.adjust(methods['fallback'], offsets, beta)
            labels, losses = compare(methods | {'outside': forecasts[key]}, counts, 21)
            errors.append(w * losses.mean(1))
        mse = np.sum(errors, axis=0)
        rivals = dict(nominee=labels.index('fallback'), historical=int(mse[:FIELD].argmin()),
                      expanded=int(mse[:-1].argmin()))
        matches = {k: dict(name=labels[j], mse=mse[j], gain_pct=100 * (1 - mse[-1] / mse[j]))
                   for k, j in rivals.items()}
        reports[site] = dict(blocks=len(blocks), excluded=site, sources=sorted(set(sources) - {site}),
                             calibrated_mse=mse[-1], matches=matches)
        print(site, {k: round(v['gain_pct'], 5) for k, v in matches.items()})
    file = out / 'secondary.npz'
    with file.open('xb') as f:
        np.savez_compressed(f, **forecasts)
    write(out / 'secondary.json', dict(plan=PLAN, code=sha(Path(__file__)), forecasts=sha(file),
          replay=REPLAY, issued=ISSUED, features=features, exploratory=reports))


if __name__ == '__main__':
    study(*map(Path, sys.argv[1:]))
