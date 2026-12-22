"""Pair family 215 with its two 16-cell controls and the 128-cell family 213 nominee."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_short_packets as packets
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_keys import SITES, TARGETS
from scripts.repeat_sparse_score import GRID, compare


def columns(report, protocol, rosters):
    names = {213: ('sparse',), 215: ('limited', 'anchored', 'reliability')}[protocol]
    if (report['protocol'] != protocol or report['nominee'] != names[-1]
            or report['markers'] != list(TARGETS) or report['grid'] != GRID.tolist()
            or set(report['sites']) != set(SITES)
            or protocol == 215 and (report['secondary_to'] != 213 or report['reference_cells'] != 16)):
        raise ValueError('Different task or reference budget')
    selected = {}
    for site, study in report['sites'].items():
        donors = rosters[site]['donors']
        methods = study['methods']
        scores = np.asarray(study['scores'])
        if (study['donors'] != sorted(donors)
                or study['pools'] != [donors[key]['pool'] for key in sorted(donors)]
                or scores.shape != (len(donors), len(methods))
                or not np.isfinite(scores).all() or scores.min() < 0
                or any(methods.count(name) != 1 for name in names)):
            raise ValueError('Inconsistent participant order, batch, methods or losses')
        selected[site] = {name: scores[:, methods.index(name)].tolist() for name in names}
    return selected


def load(root, path, protocol, rosters):
    replay = json.loads((root/'replay.json').read_bytes())
    if replay['protocol'] != protocol or replay['score_sha256'] != digest(path):
        raise ValueError('Scores do not match the independent replay')
    with gzip.open(path) as stream:
        return columns(json.load(stream), protocol, rosters)


def paired(full, short, draws=65536):
    comparisons = {}
    for rival in ('limited', 'anchored', 'sparse'):
        equal = rival != 'sparse'
        reference = short[rival] if equal else full[rival]
        stats = compare(np.column_stack((reference, short['reliability'])),
                        [rival, 'reliability'], draws, protocol=215)
        stats['equal_input'] = equal
        if not equal:
            # Cost uses the 128-reference loss as denominator and reverses the gain sign.
            bounds = stats['percent_uncertainty']
            stats['cost_percent'] = -stats['percent'] if stats['percent'] is not None else None
            stats['cost_percent_uncertainty'] = (
                {key: [-hi, -lo] for key, (lo, hi) in bounds.items()} if bounds else None
            )
        comparisons[rival] = stats
    return comparisons


def evaluate(parent, root, full_scores, short_scores):
    # The prefix-only reader checks the first 16 pairs and all 768 visible query rows.
    # Require identical query barcodes, order and measured outcomes in both archives.
    records, queries = packets.aligned(parent, root)
    packets.inventory(root, 'outcomes', records)
    for key, expected in packets.targets(parent, root, queries).items():
        packets.compare(root/'outcomes'/(key+'.npz'), expected)
    full = load(parent, full_scores, 213, records)
    short = load(root, short_scores, 215, records)
    return dict(protocol=215, secondary_to=213, nominee='reliability', markers=list(TARGETS),
                score_sha256={'213': digest(full_scores), '215': digest(short_scores)},
                donors={site: sorted(records[site]['donors']) for site in SITES},
                sites={site: paired(full[site], short[site]) for site in SITES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'root', 'full_scores', 'short_scores', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = evaluate(args.parent, args.root, args.full_scores, args.short_scores)
    raw = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if not args.output.exists():
        args.output.write_text(raw)
    elif args.output.read_text() != raw:
        raise ValueError('Existing budget comparisons differ')
