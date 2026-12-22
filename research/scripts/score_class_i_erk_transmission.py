"""Seal numerical ERK forecasts, then score the held blot and previously inspected Kiselev RNA."""
import argparse
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha

TIGHT = RESULTS / 'class_i_erk_transmission_tight.json.gz'
REPLAY = RESULTS / 'class_i_erk_transmission_standard.json.gz'
SEAL = RESULTS / 'class_i_erk_transmission_seal.json'
RNA = RESULTS / 'class_i_a66_rna_transfer.json.gz'


def held_erk_rows(cells):
    require(cells['C2'] == 'p-MAPK' and [cells['A1'].strip(), cells['A10'].strip()]
            == ['23rd  experiment', '24th  experiment'], 'Unrecognized ERK blot')
    raw, excess, direct = [], [], []
    for first in (3, 12):
        values = {}
        for offset, condition in ((0, 'D-0'), (2, 'B-0'), (3, 'D-1'), (5, 'B-1')):
            row = str(first + offset)
            require(cells['A' + row].strip() == condition, 'Misassigned vehicle or alpelisib arm')
            values[condition] = cells['C' + row]
        require(values['D-1'] > values['D-0'] and min(values.values()) > 0, 'Undefined measured ratios')
        raw.append(values)
        excess.append((values['B-1'] - values['B-0']) / (values['D-1'] - values['D-0']))
        direct.append(values['B-1'] / values['D-1'])
    return dict(experiments=raw, excess=excess, direct=direct)


def seal():
    fine, check = read_json(TIGHT), read_json(REPLAY)
    require(check['source_sha256'][TIGHT.name] == sha(TIGHT) and fine['sbml_sha256'] == check['sbml_sha256'],
            'Different ERK donor or model')
    ratio_drift = max(abs(fine['ratios'][a][s][k] - check['ratios'][a][s][k])
                      for a in fine['ratios'] for s in fine['ratios'][a] for k in ('excess', 'direct'))
    require(ratio_drift < .002, f'Numerical phosphosignal disagreement {ratio_drift}')
    return dict(forecasts={p.name: sha(p) for p in (TIGHT, REPLAY)}, max_ratio_drift=ratio_drift,
                alpelisib_ERK=fine['ratios']['alpelisib']['ppERK_nmol'], scorer_sha256=sha(Path(__file__)))


def score(source):
    from fit_pip3_a66_transfer import workbook_cells
    from score_class_i_a66_rna import projection, summarize

    frozen = read_json(SEAL)
    require(frozen == seal(), 'Frozen predictions changed')
    require(sha(source) == '6a0e1c5158a3c108d50b7ad5de2951659745a0c6436d70bae8716fa4316ce072',
            'Different source blot')
    observed_erk = held_erk_rows(workbook_cells(source, 'PEGFR-MAPK'))
    tight, coarse, native = read_json(TIGHT), read_json(REPLAY), read_json(RNA)
    errors = {}
    for arm in ('alpelisib', 'alpelisib_native'):
        predicted = tight['ratios'][arm]['ppERK_nmol']
        errors[arm] = {k: mean(abs(predicted[k] - x) for x in observed_erk[k]) for k in ('direct','excess')}
    genes = list(native['forecasts']['lipid_fit'])
    def predictions(cell):
        return {g: projection(cell['arms']['vehicle'], cell['arms']['A66'], cell['minutes'], g) for g in genes}
    updated, check = predictions(tight), predictions(coarse)
    drift = max(abs(a - b) for g in genes for a, b in zip(updated[g]['own_baseline'], check[g]['own_baseline']))
    require(drift < 1e-4, f'Unstable RNA prediction {drift}')
    scores = {}
    for method, observations in native['observations'].items():
        scores[method] = {}
        for contrast in ('own_baseline','direct','late_vs_inhibitor_only'):
            def series(record):
                value = record[contrast]
                return value if isinstance(value, list) else [value]
            rosters = {'registered': set(observations) - {'DUSP6','MYC'}, 'historical_misses':
                       set(native['persistent_targets']) & set(observations), 'MYC': {'MYC'}, 'DUSP6': {'DUSP6'}}
            scores[method][contrast] = {}
            for panel, roster in rosters.items():
                truth = {g: series(observations[g]) for g in sorted(roster)}
                scores[method][contrast][panel] = {arm: summarize(truth, {g: series(pred[g]) for g in truth}) for arm, pred in
                    [('native', native['forecasts']['lipid_fit']), ('effective_ERK', updated)]}
    return dict(held_alpelisib=observed_erk, average_absolute_erk_error=errors, phosphosignal=tight['ratios'],
                scores=scores, predictions=updated, max_RNA_drift_log2=drift,
                source_sha256={p.name: sha(p) for p in (SEAL, RNA, source, Path(__file__))})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=['seal', 'score'])
    cli.add_argument('--workbook', type=Path)
    args = cli.parse_args()
    if args.phase == 'seal':
        save(SEAL, seal())
    else:
        require(args.workbook is not None, 'The score needs the deposited immunoblot workbook')
        save(RESULTS / 'class_i_erk_transmission_transfer.json.gz', score(args.workbook))
