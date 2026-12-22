"""Pair family 218's six controls and the 16-versus-128 reference costs on identical queries."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_reduced_packets as packets
from scripts.repeat_additional_keys import SITES, TARGETS
from scripts.repeat_panel_holdout import digest
from scripts.repeat_reduced_score import GRID, NOMINEE, compare


CONTROLS = ('reliability', 'fixed16', 'marker16', 'sparsity16', 'anchored', 'limited')
SHARED = ('marginal', 'ridge_cdf_100', 'forest_shared_2', 'kumo', 'tabdpt', 'cytovi', 'direct')


def columns(report, protocol, rosters):
    names = {214: (*SHARED, 'pooled'), 218: (*SHARED, *CONTROLS, NOMINEE)}[protocol]
    if (report['protocol'] != protocol or report['nominee'] != names[-1]
            or report['markers'] != list(TARGETS) or report['grid'] != GRID.tolist()
            or set(report['sites']) != set(SITES) or report['primary_sites'] != list(SITES)
            or report['secondary_sites'] or not report['claim_eligible_by_size']
            or protocol == 214 and report.get('reference_cells', 128) != 128
            or protocol == 218 and (report['secondary_to'] != 214 or report['reference_cells'] != 16)):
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
                or methods[-1] != names[-1] or any(methods.count(name) != 1 for name in names)):
            raise ValueError('Inconsistent participant order, batch, methods or losses')
        selected[site] = {name: scores[:, methods.index(name)] for name in names}
    return selected


def load(folder, path, protocol, rosters):
    replay = json.loads((folder/'replay.json').read_bytes())
    auth = json.loads((folder/'authorized.json').read_bytes())
    sha = digest(path)
    if (replay['protocol'] != protocol or replay['score_sha256'] != sha
            or set(replay['sites']) != set(SITES)):
        raise ValueError('Scores do not match the independent replay')
    for site, record in replay['sites'].items():
        if (record['score_sha256'] != sha or record['bank_sha256'] != auth['banks'][site]
                or digest(folder/f'{site}_bank.json') != record['bank_sha256']):
            raise ValueError('Different forecast bank or replayed scores')
    with gzip.open(path) as stream:
        report = json.load(stream)
    if report['authorization'] != auth or report['nominee'] != replay['nominee']:
        raise ValueError('Different authorization or replay nominee')
    return columns(report, protocol, rosters)


def paired(full, short, draws=65536):
    def contrast(rival, candidate, equal):
        reference = short[rival] if equal else full[rival]
        labels = [rival, candidate] if rival != candidate else [rival+'_128', candidate+'_16']
        stats = compare(np.column_stack((reference, short[candidate])), labels, draws)
        stats.update(equal_input=equal, candidate=candidate, rival=rival)
        if not equal:
            # A positive cost is extra error at 16 relative to the 128-cell loss.
            bounds = stats['percent_uncertainty']
            stats['cost_percent'] = -stats['percent'] if stats['percent'] is not None else None
            stats['cost_percent_uncertainty'] = (
                {key: [-hi, -lo] for key, (lo, hi) in bounds.items()} if bounds else None
            )
        return stats

    comparisons = {key: contrast(key, NOMINEE, True) for key in CONTROLS}
    comparisons['pooled'] = contrast('pooled', NOMINEE, False)
    comparisons['same_method'] = {key: contrast(key, key, False) for key in SHARED}
    return comparisons


def evaluate(parent, root, full_scores, short_scores):
    pinned = packets.authorize(root)
    for key in ('scored.json', 'scored.sha256', 'replay.json', 'authorized.json'):
        source = packets.signed(root, 'parent_targets/'+key, pinned)
        if source.read_bytes() != (parent/key).read_bytes():
            raise ValueError('Changed parent release')
    scored = packets.stage(parent, 'scored')
    if scored['scored/results/repeat_pooled_scores.json.gz'] != digest(full_scores):
        raise ValueError('Changed parent scores')
    designs = [packets.stage(folder, 'design') for folder in (parent, root)]
    for key in ('weights/stable.pt', 'weights/spectrum.pt'):
        # Require each checkpoint to match both design manifests.
        for folder in (parent, root):
            packets.signed(folder, key, *designs)

    # Project the first 16 reference rows again, then match the original measurement,
    # staged copy and new outcome packet including all 768 query barcodes in order.
    queries = packets.project(parent, root, write=False)
    for folder in (parent, root):
        packets.inventory(folder, 'outcomes', queries)
    for token, expected in packets.targets(root, queries, pinned).items():
        key = f'outcomes/{token}.npz'
        packets.compare(packets.signed(parent, key, scored), expected)
        packets.compare(root/key, expected)
    records = packets.rosters(root, packets.stage(root, 'inputs'))
    full = load(parent, full_scores, 214, records)
    short = load(root, short_scores, 218, records)
    return dict(protocol=218, secondary_to=214, nominee=NOMINEE, markers=list(TARGETS),
                score_sha256={'214': digest(full_scores), '218': digest(short_scores)},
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
        with args.output.open('x') as stream:
            stream.write(raw)
    elif args.output.read_text() != raw:
        raise ValueError('Existing budget comparisons differ')
