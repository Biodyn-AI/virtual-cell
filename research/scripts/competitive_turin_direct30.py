"""Cross-laboratory direct-target RNA detection using frozen WTC iPSC parameters."""

import argparse
from collections import defaultdict
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_wtc_states30 import RETAINED
from competitive_wtc_states30_detection import predict

PREFIX = 'competitive_turin_direct30'


def read_counts(path, stage):
    batches = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            key = row['state'], row['target'], row['batch']
            size = (int(row['n_target']), int(row['n_control']))
            bins = batches[key]
            if bins and bins['size'] != size:
                raise ValueError('Changing group counts')
            bins['size'] = size
            count = int(row['umi'])
            if count in bins:
                raise ValueError('Duplicate histogram bin')
            bins[count] = int(row['cells'])
    output = defaultdict(list)
    for (state, target, batch), bins in batches.items():
        treated, control = bins.pop('size')
        histogram = np.array([bins[i] for i in range(max(bins) + 1)])
        if (
            min(treated, control) < 15
            or histogram.min() < 0
            or histogram.sum() != (control if stage == 'controls' else treated)
        ):
            raise ValueError('Incorrect histogram total or ineligible group')
        output[state, target].append((batch, treated, control, histogram))
    return output


def paired(candidate, other):
    # Enumerate every ordered target-resample. Discrete empirical quantiles retain
    # the full sampling support even at two target identities.
    differences = np.array(other) - np.array(candidate)
    n = len(differences)
    if not 1 <= n <= 6:
        raise ValueError(
            'This small-sample comparison accepts one through six independent intervention labels'
        )
    draws = np.array(list(itertools.product(range(n), repeat=n)))
    estimates = differences[draws].mean(1)
    wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
    return dict(
        gain=float(differences.mean()),
        ci95=np.quantile(estimates, [0.025, 0.975], method='inverted_cdf').tolist(),
        wins=wins,
        losses=losses,
        ties=n - wins - losses,
        sign_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
        per_target=differences.tolist(),
        resamples=len(estimates),
    )


def freeze(controls, source_dir, results):
    source_file = results / 'competitive_wtc_states30_detection_frozen.json.gz'
    source = load(source_file)
    trained = source['model']
    with np.load(source_dir / 'controls.npz') as c, np.load(source_dir / 'treated.npz') as t:
        if [file_hash(source_dir / (key + '.npz')) for key in ('controls', 'treated')] != source[
            'training_inputs'
        ]:
            raise ValueError('The source controls or treated frequencies differ from the fitted model')
        source_control = dict(zip(c['targets'].tolist(), c['values'][:, -1]))
        source_treated = dict(zip(t['targets'].tolist(), t['values']))
    states = defaultdict(dict)
    for (state, target), rows in read_counts(controls, 'controls').items():
        is_covered = target in trained['target_rates']
        fallback = dict(
            trained,
            target_rates={target: trained['target_rates'].get(target, trained['retention'])},
            target_ratios={target: trained['target_ratios'].get(target, trained['simple_ratio'])},
        )
        weighted = []
        coverage = {}
        for batch, n_target, n_control, hist in rows:
            rates = np.asarray(RETAINED)[:, None]
            detected = (1 - (1 - rates) ** np.arange(len(hist))) @ (hist / hist.sum())
            weighted.append(n_target * detected)
            coverage[batch] = dict(treated=n_target, control=n_control)
        denominator = sum(row[1] for row in rows)
        grid = np.array(weighted).sum(0) / denominator
        estimates = {k: float(v[0]) for k, v in predict([target], grid[None, :], fallback).items()}
        if is_covered:
            estimates['source_absolute'] = float(source_treated[target])
            estimates['source_change'] = float(
                np.clip(estimates['unchanged'] + source_treated[target] - source_control[target], 0, 1)
            )
        estimates['thinning_with_shared_fallback'] = estimates['target_specific_thinning']
        estimates['ratio_with_shared_fallback'] = estimates['target_specific_ratio']
        if not is_covered:
            del estimates['target_specific_thinning'], estimates['target_specific_ratio']
        states[state][target] = dict(coverage=coverage, source_specific=is_covered, forecasts=estimates)
    if sorted(states) != ['hiPSC', 'hiPSC primed'] or any(len(targets) != 6 for targets in states.values()):
        raise ValueError('Unexpected target eligibility in the registered Turin study')
    output = results / (PREFIX + '_frozen.json.gz')
    dump(
        output,
        dict(
            states=dict(states),
            source_sha256=file_hash(source_file),
            controls_sha256=file_hash(controls),
            plan_sha256=file_hash(Path(__file__).resolve().parents[1] / 'docs' / (PREFIX + '_plan.md')),
        ),
    )
    print('Sealed', file_hash(output), flush=True)


def score(treated, controls, results):
    frozen = results / (PREFIX + '_frozen.json.gz')
    record = load(frozen)
    if file_hash(controls) != record['controls_sha256']:
        raise ValueError('Receiving control histogram differs from the sealed forecast')
    observations = read_counts(treated, 'treated')
    reports = {}
    for state, cases in record['states'].items():
        observed = {}
        for target, case in cases.items():
            rows = observations[state, target]
            cover = {b: dict(treated=n, control=c) for b, n, c, _ in rows}
            if cover != case['coverage']:
                raise ValueError('Treated and preset control batch coverage differ')
            positive = int(sum(hist[1:].sum() for _, _, _, hist in rows))
            total = int(sum(n for _, n, _, _ in rows))
            observed[target] = dict(
                positive=positive, zero=total - positive, total=total, frequency=positive / total
            )
        groups = {}
        for name, targets, candidate in (
            (
                'source_overlap',
                [t for t in cases if cases[t]['source_specific']],
                'target_specific_thinning',
            ),
            ('all_targets', list(cases), 'shared_thinning'),
        ):
            methods = set.intersection(*(set(cases[t]['forecasts']) for t in targets))
            if name == 'source_overlap':
                methods -= {'thinning_with_shared_fallback', 'ratio_with_shared_fallback'}
            truth = np.array([observed[t]['frequency'] for t in targets])
            errors = {
                m: abs(truth - np.array([cases[t]['forecasts'][m] for t in targets]))
                for m in sorted(methods)
            }
            contrasts = {m: paired(errors[candidate], e) for m, e in errors.items() if m != candidate}
            groups[name] = dict(
                targets=targets,
                candidate=candidate,
                mae={m: float(e.mean()) for m, e in errors.items()},
                paired=contrasts,
                descriptive_all_wins=all(v['wins'] == len(targets) for v in contrasts.values()),
            )
        reports[state] = dict(observed=observed, groups=groups)
    dump(
        results / (PREFIX + '_scores.json.gz'),
        dict(forecast_sha256=file_hash(frozen), treated_sha256=file_hash(treated), states=reports),
    )
    for state, rec in reports.items():
        print(state, rec['observed'], {k: v['mae'] for k, v in rec['groups'].items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='stage', required=True)
    for stage, fields in [
        ('freeze', ('controls', 'source_dir', 'results')),
        ('score', ('treated', 'controls', 'results')),
    ]:
        parser = subs.add_parser(stage)
        for field in fields:
            parser.add_argument(field, type=Path)
    opts = vars(cli.parse_args())
    {'freeze': freeze, 'score': score}[opts.pop('stage')](**opts)
