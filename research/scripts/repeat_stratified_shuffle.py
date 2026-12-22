"""Exploratory family 210 shuffle within donor, acquisition library and visible-depth band."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.repeat_panel_audit import require, require_release
from scripts.repeat_panel_replay import banks
from scripts.repeat_panel_scores import NOMINEE, SITES, compare, load_forecast
from scripts.repeat_surface_confirmation import order
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, WIDTHS


METHOD_COUNT = 106
SHUFFLES = 1000
SEED = 20261214210


def strata(site, ids, visible):
    """Partition a single donor by run and quarter-octave visible count intervals."""
    patterns = {'NIH': r'(B[123]/[1-9][0-9]*)/[^/]+', 'Xvir': r'(XVIR1-POOL-SCG[0-9]+)_.+'}
    require(len(set(ids)) == len(ids) and visible.shape == (len(ids), 20)
            and visible.dtype.kind in 'iu' and visible.min() >= 0, 'Invalid visible panel')
    depth = visible.sum(axis=1, dtype=np.int64)
    require(depth.min() > 0, 'Ineligible visible count')
    groups = defaultdict(list)
    for i, (code, band) in enumerate(zip(ids, np.floor(4*np.log2(depth)), strict=True)):
        match = re.fullmatch(patterns[site], code)
        require(match, 'Unrecognized library prefix')
        groups[match[1], int(band)].append(i)
    return [np.asarray(groups[key]) for key in sorted(groups)]


def permuted(cdf, y, groups, rng):
    """Move seven-marker profiles together. Only the loss cross term changes."""
    truth = y[..., None] <= GRID[:-1]
    loss = float((np.square(cdf.astype(float)-truth) @ WIDTHS).mean())
    losses = np.full(SHUFFLES, loss)
    expected = loss
    moved = 0
    for cells in groups:
        n = len(cells)
        if n == 1:
            continue
        # A matrix entry pairs one cell's forecast and another cell's observed vector.
        cross = (cdf[cells]*WIDTHS).reshape(n, -1) @ truth[cells].reshape(n, -1).T
        cross *= 2/y.size
        matched = np.trace(cross)
        expected += matched - cross.sum()/n
        assignment = rng.permuted(np.broadcast_to(np.arange(n), (SHUFFLES, n)), axis=1)
        moved += np.count_nonzero(assignment != np.arange(n))
        losses += matched - cross[np.arange(n), assignment].sum(1)
    return loss, losses, float(expected), moved


def scored(root, archive):
    """Require authorization and consistent completed primary reports at both sites."""
    require_release(root)
    registered = banks(root)
    report = json.loads(gzip.decompress(archive))
    require(report['protocol'] == 210 and report['nominee'] == NOMINEE
            and set(report['sites']) == set(SITES) and report['markers'] == list(TARGETS)
            and report['grid'] == GRID.tolist() and report['issued'] == verify_stage(root, 'issued')
            and report['authorization'] == json.loads((root/'authorized.json').read_bytes()),
            'Score archive does not describe this release')
    expected = {}
    for site, count in SITES.items():
        bank = registered[site]
        study = report['sites'][site]
        methods = order(bank['methods'])
        scores = np.asarray(study['scores'])
        require(bank['nominee'] == NOMINEE and len(bank['methods']) == METHOD_COUNT
                and len(set(methods)) == len(methods) and study['methods'] == methods
                and len(bank['entries']) == count and study['donors'] == sorted(bank['entries'])
                and study['primary']['donors'] == count and study['primary']['competitors'] == len(methods)-1
                and scores.shape == (count, len(methods)) and np.isfinite(scores).all()
                and abs(scores[:, -1].mean()-study['primary']['loss']) < 1e-10,
                'Missing or inconsistent scored site')
        expected[site] = dict(zip(study['donors'], scores[:, -1], strict=True))
    return registered, expected


def measure(root, site, bank, expected):
    rng = np.random.default_rng(SEED)
    matched, random, exact = [], [], []
    blocks = fixed = moved = 0
    for donor, previous in expected.items():
        path = root/'calibration'/(donor+'.npz')
        ids, forecasts = load_forecast(root, path, bank)
        with np.load(path) as sample, np.load(root/'outcomes'/path.name) as outcome:
            require(ids.shape == (768,) and sample['reference_ids'].shape == (128,)
                    and len(set(ids) | set(sample['reference_ids'])) == 896
                    and np.array_equal(ids, outcome['ids']), 'Mismatched query cells')
            groups = strata(site, ids, sample['query'])
            y = outcome['y']
        require(y.shape == (768, 7) and y.dtype.kind in 'iu' and y.min() >= 0, 'Invalid counts')
        loss, shuffled, mean, changed = permuted(forecasts[-1], y, groups, rng)
        del forecasts
        require(abs(loss - previous) < 1e-10, 'Does not reproduce the scored consensus loss')
        matched.append(loss)
        random.append(shuffled)
        exact.append(mean)
        moved += changed
        blocks += len(groups)
        fixed += sum(len(g) == 1 for g in groups)
    # Match the primary shuffle comparison. The exact conditional expectation
    # checks Monte Carlo noise without fitting any new parameters.
    random = np.asarray(random)
    stats = compare(np.c_[random.mean(1), matched], ['stratified_shuffle', NOMINEE])
    cells = len(matched)*768
    draws = random.mean(0)
    return dict(**stats, cells=cells, strata=blocks, movable_cells=cells-fixed,
                fraction_moved=moved/(cells*SHUFFLES), expected_fraction_moved=1-blocks/cells,
                expected_shuffled_loss=float(np.mean(exact)),
                monte_carlo_se=float(draws.std(ddof=1)/np.sqrt(SHUFFLES)),
                permutation_p=float((1+(draws <= np.mean(matched)+1e-12).sum())/(1+SHUFFLES)))


def run(root, score):
    archive = score.read_bytes()
    registered, expected = scored(root, archive)
    return dict(protocol=210, exploratory=True, nominee=NOMINEE, permutations=SHUFFLES, seed=SEED,
                score_sha256=hashlib.sha256(archive).hexdigest(),
                sites={site: measure(root, site, registered[site], expected[site]) for site in SITES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('score', type=Path, help='Completed family 210 primary score JSON.gz')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error('Use normal Python assertions and a new output file')
    try:
        report = run(args.root, args.score)
    except Exception as error:
        raise SystemExit(f'Stratified shuffle failed ({type(error).__name__})') from None
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
