"""Audit CytoVI and all its pairs independently and examine shared processing groups."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation_replay import GRID, grouped, intervals
from scripts.repeat_surface_depth_replay import PREVIOUS, PROPOSAL, statistics
from scripts.repeat_surface_replay import PUBLIC, check


def integrate_added(cdf, specialist, y, grid):
    """Use the squared distance between two CDFs to reconstruct the loss of their average."""
    truth = y[..., None] <= grid[:-1]
    widths = np.diff(np.log1p(grid))
    specialist = specialist.astype(float)
    alone = (((specialist - truth)**2) @ widths).mean()
    losses = [alone]
    for forecast in cdf:
        single = (((forecast.astype(float) - truth)**2) @ widths).mean()
        distance = (((forecast - specialist)**2) @ widths).mean()
        losses.append((single + alone)/2 - distance/4)
    return np.asarray(losses)


def donor(root, key, names):
    filename = key + '.npz'
    with np.load(root/'outcomes'/filename) as z:
        ids, y = z['ids'], z['y']
    with np.load(root/'cytovi'/filename) as z:
        np.testing.assert_array_equal(ids, z['ids'])
        if z['source'].item() != hashlib.sha256((root/'calibration'/filename).read_bytes()).hexdigest():
            raise ValueError('Wrong specialist input')
        specialist = z['cdf']
    labels, blocks = [], []
    for group in ('traditional', *('public/'+k for k in PUBLIC), 'neural', 'confirmation',
                  'sensitivity', 'depth_predictions'):
        with np.load(root/group/filename) as z:
            np.testing.assert_array_equal(ids, z['ids'])
            labels.extend(z['names'].tolist() if 'names' in z else [group.split('/')[-1]])
            block = z['cdf']
            blocks.extend([block] if block.ndim == 3 else block)
    if labels != names or len(blocks) != 96 or specialist.shape != (768, 7, len(GRID)-1):
        raise ValueError('Unexpected method or grid')
    return integrate_added(blocks, specialist, y, GRID)


def merge(labels, original, names, added):
    """Append the specialist losses to a previously audited contest, leaving the nominee last."""
    if len(set(names)) != len(names) or set(names) != {k for k in labels if '+' not in k}:
        raise ValueError('Wrong single entries')
    columns = ['cytovi'] + ['cytovi+'+key for key in names]
    omit = columns.index('cytovi+'+labels[-1])
    columns.pop(omit)
    scores = np.column_stack((original[:, :-1], np.delete(added, omit, axis=1), original[:, -1]))
    return [*labels[:-1], *columns, labels[-1]], scores


def clustered(scores, pools, draws=65536):
    """Draw intact groups, retaining one vote per donor in each sampled group."""
    groups, membership, sizes = np.unique(pools, return_inverse=True, return_counts=True)
    if len(groups) < 2 or len(scores) != len(pools):
        raise ValueError('Need multiple groups and a label for each donor')
    total = np.zeros((len(groups), scores.shape[1]))
    np.add.at(total, membership, scores)
    counts = np.random.default_rng(209).multinomial(len(groups), np.full(len(groups), 1/len(groups)), draws)
    weights = counts / (counts @ sizes)[:, None]
    best = np.full(draws, np.inf)
    for batch in np.array_split(total[:, :-1], 64, axis=1):
        if batch.shape[1]:
            best = np.minimum(best, (weights @ batch).min(1))
    margin = best - weights @ total[:, -1]
    omitted = (total.sum(0) - total) / (len(scores)-sizes)[:, None]
    mean = scores.mean(0)
    return dict(groups=len(groups), sizes=sizes.tolist(), draws=draws, seed=209,
                gain=float(mean[:-1].min()-mean[-1]), **intervals(margin),
                percent_uncertainty=intervals(100*margin/best),
                leave_one_group_gain=(omitted[:, :-1].min(1)-omitted[:, -1]).tolist())


def audit(root, earlier, expanded):
    names = [name for name in earlier['methods'] if '+' not in name]
    if (expanded['added'] != ['cytovi'] + ['cytovi+'+k for k in names]
            or earlier['donors'] != expanded['donors'] or names[33:38] != list(PUBLIC)):
        raise ValueError('Unexpected specialist columns or donors')
    added = np.stack([donor(root, key, names) for key in earlier['donors']])
    check({'additional_scores': added}, expanded)
    report = dict(max_absolute_delta=float(np.abs(added-expanded['additional_scores']).max()))
    public = {*names[:38], 'cytovi'}
    for nominee, prefix in ((PREVIOUS, 'previous_'), (PROPOSAL, '')):
        labels, scores = merge(earlier[prefix+'methods'], np.asarray(earlier[prefix+'scores']),
                               names, added)
        if labels[-1] != nominee or len(set(labels)) != 4657:
            raise ValueError('Invalid symmetric contest')
        check(statistics(scores, labels), expanded[nominee])
        indices = [i for i, key in enumerate(labels) if set(key.split('+')) <= public] + [-1]
        if len(indices) != 781:
            raise ValueError('Invalid conventional and public contest')
        check(statistics(scores[:, indices], [labels[i] for i in indices]),
              expanded['conventional'][nominee])
        pools = grouped(scores, earlier['pools'])
        report[nominee] = dict(
            groups=statistics(pools, labels, 16384),
            public_groups=statistics(pools[:, indices], [labels[i] for i in indices], 16384),
            clustered=clustered(scores, earlier['pools']),
            public_clustered=clustered(scores[:, indices], earlier['pools']))
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('scores', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    base = (args.scores/'repeat_surface_depth_scores.json.gz').read_bytes()
    encoded = (args.scores/'repeat_surface_specialist.json.gz').read_bytes()
    earlier = json.loads(gzip.decompress(base))
    expanded = json.loads(gzip.decompress(encoded))
    if hashlib.sha256(base).hexdigest() != expanded['symmetric_sha256']:
        raise ValueError('Mismatched symmetric comparison')
    findings = dict(specialist_sha256=hashlib.sha256(encoded).hexdigest(), sites={})
    for site in ('Oxford', 'Cambridge'):
        findings['sites'][site] = audit(args.root, earlier['sites'][site], expanded['sites'][site])
        print(site, 'verified', flush=True)
    args.output.write_text(json.dumps(findings, indent=2, allow_nan=False)+'\n')
