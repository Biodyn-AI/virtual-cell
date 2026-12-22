"""Explore acquisition shift in the closed family 213 study. No model is fit here."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_depth_matched import resolve
from scripts.repeat_residual_diagnosis import components, report_pair
from scripts.repeat_sparse_keys import INPUTS, SITES, TARGETS
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, WIDTHS


RECOVERY = Path(__file__).resolve().parents[1] / 'results/repeat_sparse_recovery.json'
CD27 = INPUTS.index('CD27')


def verify_replay(root):
    recovery = json.loads(RECOVERY.read_bytes())
    if not __debug__ or verify_stage(root, 'scored') != recovery['stages']['scored']:
        raise ValueError('Require the archived scored release and active assertions')
    replay = json.loads((root / 'replay.json').read_bytes())
    expected = recovery['outputs_sha256']['results/repeat_sparse_scores.json.gz']
    if replay['protocol'] != 213 or replay['nominee'] != 'sparse' or replay['score_sha256'] != expected:
        raise ValueError('Unexpected replay')
    return replay


def exposure(x, y, references):
    """Pool equal-sized donor samples for quantiles. Compute correlations within donors."""
    ref = x[:, :references]
    zero = (ref == 0).mean((1, 2))
    ro = np.log1p(x[:, :, INPUTS.index('CD45RO')])
    ra = np.log1p(y[:, :, TARGETS.index('CD45RA')])
    correlations = [np.corrcoef(u, v)[0, 1] for u, v in zip(ro, ra, strict=True)]
    return dict(reference_zeros=int((ref == 0).sum()), reference_measurements=ref.size,
                reference_zero_fraction_range=[zero.min(), zero.max()],
                reference_cd27_ge2=int((ref[:, :, CD27] >= 2).sum()), reference_cells=ref.shape[0]*references,
                median_detected=float(np.median(np.count_nonzero(x, axis=2))),
                median_visible_total=float(np.median(x.sum(2))),
                cd27_zero_fraction=float((x[:, :, CD27] == 0).mean()),
                mean_cd45ro_ra_correlation=float(np.mean(correlations)))


def subset(x, y, model, rival):
    """Sum over cells so the subset and its complement add to the observed loss contrast."""
    select = x[:, CD27] >= 2
    observed = y[select, :, None] <= GRID[:-1]
    forecasts = np.stack([model[select], rival[select]]).astype(float)
    losses = np.square(forecasts - observed) @ WIDTHS
    gain = (losses[1] - losses[0]).mean(1).sum()
    # Integrate the survival functions over exactly the scoring grid.
    log_sums = ((1 - np.stack([observed, *forecasts])) @ WIDTHS).sum(1)
    return int(select.sum()), gain, log_sums


def summarize(root, site, replay, inputs):
    record = replay['sites'][site]
    raw = (root / f'{site}_bank.json').read_bytes()
    if sha256(raw).hexdigest() != record['bank_sha256']:
        raise ValueError('Changed prediction bank')
    bank = json.loads(raw)
    primary = record['primary']
    winner = primary['winner']
    # Compare Berlin's chosen pair across both studies without relabeling it as a new candidate.
    keys = list(dict.fromkeys([winner, 'starting', replay['sites']['Berlin']['primary']['winner']]))
    panels, changes, groups = [], [], []
    for token in sorted(bank['entries']):
        path = root / 'calibration' / (token + '.npz')
        if sha256(path.read_bytes()).hexdigest() != inputs['calibration/' + path.name]:
            raise ValueError('Changed reference or query inputs')
        cdf, y = read_panel(root, path, bank)
        forecasts = dict(zip(bank['methods'], cdf, strict=True))
        model = forecasts['sparse']
        baseline = components(model, y)
        rivals = [resolve(k, forecasts, {}) for k in keys]
        changes.append([components(rival, y) - baseline for rival in rivals])
        with np.load(path) as sample:
            panels.append((np.vstack([sample['x'], sample['query']]), np.vstack([sample['y'], y])))
            groups.append(subset(sample['query'], y, model, rivals[0]))
        del rivals, model, forecasts, cdf

    changes = np.asarray(changes)
    gains = changes[:, 0, 0].mean(1)
    np.testing.assert_allclose(gains, primary['donor_gains_vs_point_rival'], atol=1.e-11, rtol=0)
    contrasts = {k: report_pair(changes[:, j], TARGETS, 213) for j, k in enumerate(keys)}
    x, y = (np.stack(block) for block in zip(*panels, strict=True))
    counts, gain_sums, grid_sums = (np.stack(block) for block in zip(*groups, strict=True))
    selected = int(counts.sum())
    total = len(panels) * 768
    means = grid_sums.sum(0) / selected
    cd27 = dict(query_cells=total, selected=selected, donors_selected=int((counts > 0).sum()),
                donors_worse=int((gain_sums < 0).sum()), contribution=gain_sums.sum()/total,
                complement=gains.mean()-gain_sums.sum()/total,
                grid_means=dict(zip(['measured', 'sparse', 'winner'], means.tolist(), strict=True)))
    ref_zero = (x[:, :128] == 0).mean((1, 2))
    return dict(donors=len(panels), exposure=exposure(x, y, 128), fixed_winner=winner,
                reference_zeros_vs_excess_loss=np.corrcoef(ref_zero, -gains)[0, 1],
                contrasts=contrasts, cd27_ge2=cd27)


def measure(root):
    replay = verify_replay(root)
    inputs = {path: digest for digest, path in
              (row.split('  ', 1) for row in (root / 'inputs.sha256').read_text().splitlines())}
    sites = {site: summarize(root, site, replay, inputs) for site in SITES}
    return dict(protocol=213, exploratory=True, targets=TARGETS, score_sha256=replay['score_sha256'],
                sign='rival loss minus sparse loss', sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    encoded = json.dumps(measure(args.root), indent=2, allow_nan=False) + '\n'
    if args.output.exists() and args.output.read_text() != encoded:
        raise ValueError('Different stored panel diagnosis')
    if not args.output.exists():
        args.output.write_text(encoded)
