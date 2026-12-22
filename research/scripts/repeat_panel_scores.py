"""Family 210. Score the same frozen consensus on two unopened PBMC collections."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_consensus import NOMINEE
from scripts.repeat_surface_confirmation import order, ordered_loss, roster
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores
from scripts.repeat_surface_specialist import conventional
from scripts.repeat_surface_summary import lines


SITES = {'Xvir':24, 'NIH':17}


def compare(scores, methods, draws=65536, detailed=False):
    return envelope(scores, methods, len(methods)-1, draws, seed=210, detailed=detailed,
                    alpha=.05/(210*211), two_sites=True)


def load_forecast(root, path, bank):
    with np.load(path) as sample, np.load(root/'final'/path.name) as saved:
        if (saved['source'].item() != hashlib.sha256(path.read_bytes()).hexdigest()
                or saved['names'].tolist() != bank['methods']):
            raise ValueError('Unmatched methods or input panel')
        ids, cdf = saved['ids'], saved['cdf']
        np.testing.assert_array_equal(ids, sample['ids'])
    if (cdf.shape != (len(bank['methods']), 768, 7, len(GRID)-1) or cdf.dtype != np.float32
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)
            or hashlib.sha256(cdf.tobytes()).hexdigest() != bank['entries'][path.stem]):
        raise ValueError('Invalid prediction bank')
    return ids, cdf


def measure(root, site, bank):
    files, pools = roster(root, site)
    names = bank['methods']
    if (sorted(bank['entries']) != [p.stem for p in files] or len(files) != SITES[site]
            or names[-1] != NOMINEE or names[37] != 'transfer_tabicl' or len(names) < 98):
        raise ValueError('Incomplete contest')
    rng = np.random.default_rng(20261214210)
    markers, medians, shuffles, above = [], [], [], []
    for path in files:
        ids, cdf = load_forecast(root, path, bank)
        with np.load(root/'outcomes'/path.name) as observed:
            np.testing.assert_array_equal(observed['ids'], ids)
            y = observed['y']
        if y.shape != (768,7) or y.dtype.kind not in 'ui' or y.min() < 0:
            raise ValueError('Invalid measured counts')
        markers.append([ordered_loss(cdf[:,:,j:j+1], y[:,j:j+1]) for j in range(len(TARGETS))])
        medians.append(median_error(cdf, y))
        above.append((y > GRID[-1]).sum(0))
        shuffles.append(permuted_scores(cdf[-1], y, rng))
        print(path.stem, flush=True)
    by_target, medians, shuffled = map(np.asarray, (markers, medians, shuffles))
    methods, scores = order(names), by_target.mean(1)
    if len(set(methods)) != len(methods):
        raise ValueError('Ambiguous pair name')
    groups = np.array([scores[np.array(pools) == p].mean(0) for p in sorted(set(pools))])
    public, reference = conventional(methods, scores, {*names[:38], 'cytovi'})
    if len(public) != 781:
        raise ValueError('Public and conventional list changed')
    singles = np.c_[scores[:,:len(names)-1], scores[:,-1]]
    identity = compare(np.c_[shuffled.mean(1), scores[:,-1]], ['random', NOMINEE])
    identity['permutation_p'] = float((1+(shuffled.mean(0) <= scores[:,-1].mean()).sum())
                                       / (1+shuffled.shape[1]))
    return dict(methods=methods, donors=[p.stem for p in files], pools=pools,
                scores=scores.tolist(), marker_scores=by_target.tolist(),
                median_errors=medians.tolist(), shuffle_scores=shuffled.tolist(),
                grid_overflow=np.asarray(above).tolist(), primary=compare(scores, methods, detailed=True),
                single=compare(singles, names), conventional=compare(reference, public),
                technical_groups=compare(groups, methods, 16384),
                by_marker={key:compare(by_target[:,j], methods, 8192) for j,key in enumerate(TARGETS)},
                median_singles=compare(medians, names, detailed=True), assignment=identity)


def score(root):
    issued = verify_stage(root, 'issued')
    auth = json.loads((root/'authorized.json').read_bytes())
    banks = {}
    for site in SITES:
        contents = (root/(site+'_bank.json')).read_bytes()
        if hashlib.sha256(contents).hexdigest() != auth['banks'][site]:
            raise ValueError('Unauthorized numerical bank')
        banks[site] = json.loads(contents)
    if banks['NIH']['methods'] != banks['Xvir']['methods']:
        raise ValueError('Unequal fields')
    return dict(protocol=210, nominee=NOMINEE, grid=GRID.tolist(), markers=list(TARGETS), issued=issued,
                authorization=auth, sites={site:measure(root,site,bank) for site,bank in banks.items()})


def summary(report):
    for site, study in report['sites'].items():
        for key in ('primary','single','conventional','technical_groups','median_singles','assignment'):
            yield lines(site, NOMINEE, key, study[key])
        for marker in TARGETS:
            yield lines(site, NOMINEE, marker, study['by_marker'][marker])


if __name__ == '__main__':
    import csv
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    report = score(args.root)
    raw = json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if args.output.exists():
        assert gzip.decompress(args.output.read_bytes()) == raw
    else:
        args.output.write_bytes(gzip.compress(raw, mtime=0))
    rows = list(summary(report))
    with args.output.with_suffix('').with_suffix('.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
