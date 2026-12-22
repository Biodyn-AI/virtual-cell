"""Supplementary paired cost of 16 instead of 128 references after both external replays."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_external_packets as packets
from scripts import repeat_external_replay as replay
from scripts.repeat_external_issue import METHODS
from scripts.repeat_panel_holdout import digest
from scripts.repeat_surface_score import intervals


SEED = 220
DRAWS = 65536
EXCLUDED = {
    'fixed': 'Full uses the adaptive-panel expert fit. Short uses the split-panel expert fit.',
    'shape': 'Full uses local probability calibration. Short uses the reliability model correction.',
}


def common():
    return [k for k in METHODS['full'] if k in METHODS['short'] and k not in EXCLUDED]


def change(reference, delta, weights):
    """Bootstrap a ratio of means, using the same people in numerator and denominator."""
    baseline, difference = float(reference.mean()), float(delta.mean())
    base, sampled = weights @ reference, weights @ delta
    percent = 100 * difference / baseline if baseline > 0 else None
    relative = intervals(100 * sampled / base, two_sites=True) if base.min() > 0 else None
    return difference, intervals(sampled, two_sites=True), percent, relative


def cost(full, short, weights):
    delta = short - full
    point, bounds, percent, relative = change(full, delta, weights)
    return dict(loss_128=float(full.mean()), loss_16=float(short.mean()), cost=point,
                cost_uncertainty=bounds, cost_percent=percent, cost_percent_uncertainty=relative,
                wins_16=int((delta < 0).sum()), wins_128=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                donor_costs=delta.tolist(), donor_loss_128=full.tolist(), donor_loss_16=short.tolist())


def against(matched, rival, name, weights):
    gains = rival - matched
    point, bounds, percent, relative = change(rival, gains, weights)
    return dict(rival=name, loss=float(matched.mean()), rival_loss=float(rival.mean()),
                gain=point, gain_uncertainty=bounds, gain_percent=percent, gain_percent_uncertainty=relative,
                wins=int((gains > 0).sum()), losses=int((gains < 0).sum()), ties=int((gains == 0).sum()),
                donor_gains=gains.tolist())


def columns(row, checked, roster, names, protocol):
    keys, methods = sorted(roster), row['methods']
    if (row['donors'] != keys or row['pools'] != [roster[k]['pool'] for k in keys]
            or methods != replay.field(names)[0]):
        raise ValueError('Different participant, batch or method order')
    scores = np.asarray(row['scores'])
    markers = np.asarray(row['marker_scores'])
    if (scores.shape != (len(keys), len(methods))
            or markers.shape != (len(keys), len(replay.TARGETS), len(methods))
            or not np.isfinite(markers).all() or markers.min() < 0
            or not np.allclose(scores, markers.mean(1), atol=2e-14, rtol=0.)):
        raise ValueError('Inconsistent score and marker losses')
    index = {name: j for j, name in enumerate(methods)}
    public = replay.conventional(names, methods)[1][:-1]
    means = scores.mean(0)
    rivals = {'balanced': ('balanced', scores[:, index['balanced']].copy())}
    reselected = {}
    for label, eligible in [('primary', np.arange(len(methods)-1)), ('conventional', public)]:
        stats = row[label]
        winner = stats['winner']
        j = index[winner]
        if (j not in eligible or means[j] > means[eligible].min() + 2e-14
                or stats['competitors'] != len(eligible) or stats['seed'] != protocol or stats['draws'] != DRAWS
                or not np.allclose(stats['donor_gains_vs_point_rival'], scores[:, j] - scores[:, -1],
                                   atol=2e-11, rtol=0.)):
            raise ValueError('Different point winner or paired losses in the replay')
        # Point-winner win counts do not account for selection. Keep the original
        # comparisons with within-draw reselection alongside this supplementary view.
        reselected[label] = {k: stats[k] for k in ('winner', 'competitors', 'seed', 'draws', 'gain', 'percent',
                                                   'interval95', 'interval97_5', 'interval99_375',
                                                   'percent_uncertainty')}
        try:
            replay.check(reselected[label], checked[label])
        except AssertionError as error:
            raise ValueError('Different independently replayed comparison') from error
        rivals[label] = (winner, scores[:, j].copy())
    # Keep only paired columns so the two large raw score tables need never coexist.
    return dict(costs={k: scores[:, index[k]].copy() for k in common()},
                matched=markers[:, :, -1].copy(), rivals=rivals, reselected=reselected)


def load(root, budget, records, auth, issued, verified):
    folder = root / budget
    path = folder / 'scores.json.gz'
    sha = digest(path)
    audit = json.loads((folder / 'replay.json').read_bytes())
    if audit['score_sha256'] != sha:
        raise ValueError('Score digest differs from the independent replay')
    verified[budget + '/scores.json.gz'] = sha
    verified[budget + '/replay.json'] = digest(folder / 'replay.json')
    with gzip.open(path) as stream:
        report = json.load(stream)
    header = dict(protocol=replay.PROTOCOL[budget], reference_cells=packets.BUDGETS[budget],
                  primary_sites=list(replay.SITES), secondary_sites=[], claim_eligible_by_size=True,
                  budget=budget, nominee='matched')
    if budget == 'short':
        header['secondary_to'] = 219
    for record in (audit, report):
        if (any(record.get(k) != v for k, v in header.items()) or set(record['sites']) != set(records)
                or ('secondary_to' in record) != (budget == 'short')):
            raise ValueError('Invalid protocol, budget or replay header')
        for flag in ('replication_eligible', 'serial_passes'):
            if record[flag] is not all(row[flag] for row in record['sites'].values()):
                raise ValueError('Inconsistent two-cohort decision')
    if (report['authorization'] != auth or report['issued'] != auth['verified'][-1]
            or report['markers'] != list(replay.TARGETS) or report['grid'] != replay.GRID.tolist()):
        raise ValueError('Different joint authorization or marker panel')
    selected = {}
    for site, roster in records.items():
        key = f'{budget}/{site}_bank.json'
        bank = json.loads(packets.signed(root, key, issued).read_bytes())
        checked, row = audit['sites'][site], report['sites'][site]
        if (checked['score_sha256'] != sha or checked['bank_sha256'] != issued[key]
                or issued[key] != auth['banks'][budget][site] or bank['methods'] != METHODS[budget]
                or bank['nominee'] != 'matched' or bank['entries'].keys() != roster.keys()
                or bank['cli'].keys() != roster.keys()):
            raise ValueError('Different bank, participants or replayed scores')
        if any(checked[k] != row[k] for k in ('replication_eligible', 'serial_passes')):
            raise ValueError('Different replayed cohort decision')
        selected[site] = columns(row, checked, roster, bank['methods'], header['protocol'])
    return selected


def aligned(root, records, issued, targets):
    """The roster reader already matched all query rows and projected the first 16 pairs."""
    keys = {key for cohort in records.values() for key in cohort}
    for budget in packets.BUDGETS:
        packets.inventory(root / budget / 'outcomes', keys)
    for key in sorted(keys):
        paths = {}
        for budget in packets.BUDGETS:
            packets.signed(root, f'{budget}/calibration/{key}.npz', issued)
            paths[budget] = packets.signed(root, f'{budget}/outcomes/{key}.npz', targets)
        with np.load(paths['full']) as obs, np.load(root / 'full/calibration' / (key + '.npz')) as sample:
            if (set(obs.files) != {'ids', 'y'} or obs['y'].shape != (768, len(replay.TARGETS))
                    or obs['y'].dtype.kind not in 'ui' or obs['y'].min() < 0
                    or not np.array_equal(obs['ids'], sample['ids'])):
                raise ValueError('Outcomes do not match issued queries')
            packets.compare(paths['short'], obs)


def run(root, draws=DRAWS):
    issued, targets = packets.stage(root, 'issued'), packets.stage(root, 'targets')
    auth = json.loads(packets.signed(root, 'authorized.json', targets).read_bytes())
    if not auth.get('utc') or auth['verified'][-1] != json.loads((root / 'issued.json').read_bytes()):
        raise ValueError('Different joint issuance')
    packets.signed(root, 'attrition.json', issued)
    for budget in packets.BUDGETS:
        for site in replay.SITES:
            packets.signed(root, f'{budget}/{site}.json', issued)
    records = packets.rosters(root)
    verified = {k: digest(root / k) for k in ('issued.json', 'authorized.json', 'targets.json')}
    full, short = [load(root, b, records, auth, issued, verified) for b in ('full', 'short')]
    aligned(root, records, issued, targets)
    sites = {}
    for site, roster in records.items():
        n = len(roster)
        weights = np.random.default_rng(SEED).multinomial(n, [1/n]*n, draws) / n
        a, b = full[site], short[site]
        costs = {k: cost(a['costs'][k], b['costs'][k], weights) for k in common()}
        markers = {k: cost(a['matched'][:, i], b['matched'][:, i], weights)
                   for i, k in enumerate(replay.TARGETS)}
        within = {}
        for budget, row in [('full', a), ('short', b)]:
            within[budget] = {label: against(row['costs']['matched'], scores, name, weights)
                              for label, (name, scores) in row['rivals'].items()}
            for label, stats in row['reselected'].items():
                within[budget][label]['original_reselected'] = stats
        sites[site] = dict(donors=sorted(roster), costs=costs, by_marker=markers, within=within)
    return dict(supplementary=True, protocols=replay.PROTOCOL, seed=SEED, draws=draws, verified=verified,
                markers=list(replay.TARGETS), common=common(), excluded=EXCLUDED, sites=sites,
                scope='Same participants and query cells. A positive cost is extra error at 16 relative to 128.',
                families='Matched and balanced use different expert sets at each budget.',
                within_scope='Gains favor matched. Point winners are fixed here. Original tests reselect rivals.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    payload = json.dumps(run(args.root), indent=2, allow_nan=False) + '\n'
    if not args.output.exists():
        with args.output.open('x') as stream:
            stream.write(payload)
    elif args.output.read_text() != payload:
        raise ValueError('Existing supplementary costs differ')
