"""Estimate direct-transcript detection from unperturbed cells in the receiving cell state."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_wtc_states30 import RETAINED, RESPONDERS, detection_grid, index


def aggregate(values, counts, targets, minimum=50):
    batches = sorted(b for b, t in counts if t == 'NT' and counts[b, t] >= minimum)
    rows, coverage = [], {}
    for target in targets:
        eligible = {
            b: counts[b, target]
            for b in batches
            if counts.get((b, target), 0) >= minimum and (b, target) in values
        }
        if eligible:
            rows.append(sum(n * values[b, target] for b, n in eligible.items()) / sum(eligible.values()))
            coverage[target] = eligible
    if not rows:
        raise ValueError('No intervention has matched target and control coverage')
    return list(coverage), np.stack(rows), coverage


def observations(matrix, assignments, roster, mode):
    import h5py
    from competitive_wtc11_score import chunks

    with np.load(assignments) as a:
        by_barcode = dict(zip(a['barcodes'].tolist(), a['targets'].tolist(), strict=True))
        if len(by_barcode) != len(a['barcodes']):
            raise ValueError('Ambiguous cell identity')
    with h5py.File(matrix) as h:
        m = h['matrix']
        names = m['features/name'].asstr()[:]
        expression = np.flatnonzero(m['features/feature_type'].asstr()[:] == 'Gene Expression')
        totals = Counter(names[expression])
        by_gene = {names[i]: i for i in expression if totals[names[i]] == 1}
        targets = [t for t in roster if t in by_gene]
        cols = [by_gene[t] for t in targets]
        barcodes = m['barcodes'].asstr()[:]
        keep_names = set(targets) | {'NT'}
        group = [
            (b.rsplit('-', 1)[-1], by_barcode[b]) if by_barcode.get(b) in keep_names else None
            for b in barcodes
        ]
        counts = Counter()
        blocks = {}
        for lo, hi, raw in chunks(m, *m['shape'][:]):
            # Use gene-expression depth alone to discard empty droplets. Controls mode
            # reads no target-specific treated expression values into its forecast.
            present = np.asarray(raw[:, expression].sum(axis=1)).ravel() > 0
            keys = group[lo:hi]
            for key in set(keys) - {None}:
                use = np.fromiter((k == key for k in keys), bool) & present
                count = int(use.sum())
                if not count:
                    continue
                counts[key] += count
                if mode == 'controls' and key[1] == 'NT':
                    blocks.setdefault(key, []).append(raw[use][:, cols].toarray())
                if mode == 'treated' and key[1] != 'NT':
                    blocks.setdefault(key, []).append(raw[use, by_gene[key[1]]].toarray().ravel())
    values = {}
    for (batch, group_name), parts in blocks.items():
        x = np.concatenate(parts)
        if mode == 'controls':
            for j, target in enumerate(targets):
                values[batch, target] = detection_grid(x[:, j], RETAINED)
        else:
            values[batch, group_name] = np.mean(x > 0)
    return aggregate(values, counts, targets)


def learn(names, response, measured, historical):
    rates = np.array(RETAINED)
    truth = np.asarray(measured)
    error = np.abs(response - truth[:, None])
    best = int(np.argmin(error.mean(axis=0)))
    ratio = int(np.argmin(np.abs(response[:, -1, None] * rates - truth[:, None]).mean(axis=0)))
    mixtures = []
    for q in RESPONDERS:
        losses = np.abs((1 - q) * response[:, -1, None] + q * response - truth[:, None]).mean(axis=0)
        i = int(np.argmin(losses))
        mixtures.append((float(losses[i]), -q, float(rates[i])))
    _, minus_q, mix_rate = min(mixtures)
    target_ratio = np.divide(
        truth, response[:, -1], out=np.full(len(names), rates[ratio]), where=response[:, -1] > 0
    )
    return dict(
        retention=float(rates[best]),
        simple_ratio=float(rates[ratio]),
        h1_retention=historical,
        responding=-minus_q,
        mixed_retention=mix_rate,
        target_rates=dict(zip(names, rates[np.argmin(error, axis=1)])),
        target_ratios=dict(zip(names, np.clip(target_ratio, 0, 1))),
    )


def predict(names, response, fitted):
    original = response[:, -1]
    q = fitted['responding']
    ri = RETAINED.index
    return dict(
        unchanged=original,
        fixed_20=response[:, ri(0.2)],
        h1_shared=response[:, ri(fitted['h1_retention'])],
        shared_thinning=response[:, ri(fitted['retention'])],
        frequency_ratio=original * fitted['simple_ratio'],
        mixture=(1 - q) * original + q * response[:, ri(fitted['mixed_retention'])],
        target_specific_thinning=np.array(
            [response[i, ri(fitted['target_rates'][t])] for i, t in enumerate(names)]
        ),
        target_specific_ratio=original * np.array([fitted['target_ratios'][t] for t in names]),
    )


def predict_histogram(model, target, histogram):
    """Forecast one library from the frequency of 0, 1, ... observed RNA molecules."""
    target = model.get('aliases', {}).get(target, target)
    if target not in model['target_rates']:
        raise ValueError('Target is missing from the measured iPSC source panel')
    frequencies = np.asarray(histogram, dtype=float)
    if (frequencies.ndim != 1 or not np.isfinite(frequencies).all() or
            np.any(frequencies < 0) or np.any(frequencies != np.floor(frequencies)) or
            frequencies.sum() <= 0):
        raise ValueError('Expected nonnegative integer cell counts including the zero-molecule bin')
    rates = np.asarray(RETAINED)[:, None]
    detected = (1 - (1 - rates) ** np.arange(frequencies.size)) @ (frequencies / frequencies.sum())
    return {k: float(v[0]) for k, v in predict([target], detected[None, :], model).items()}


def forecast(model, target, histogram, state=None):
    record = load(model)
    canonical = record['model'].get('aliases', {}).get(target, target)
    estimates = predict_histogram(record['model'], canonical, histogram)
    if 'source_detection' in record['model']:
        source = record['model']['source_detection'][canonical]
        estimates['source_treated_fraction'] = source['treated']
        estimates['source_absolute_change'] = float(np.clip(
            estimates['unchanged'] + source['treated'] - source['control'], 0, 1))
        estimates['complete_silencing'] = 0.
    output = dict(target=target, control_cells=sum(histogram),
                  units='fraction of cells with detectable target RNA', estimates=estimates)
    if 'source_detection' in record['model']:
        output['source_calibration'] = dict(
            source_control_detection=source['control'], source_treated_detection=source['treated'],
            source_rate_identifiable=source['control'] > 0,
            shared_fallback=canonical in record.get('shared_fallback', []),
            fitted_retention=record['model']['target_rates'][canonical])
    if canonical != target:
        output['canonical_target'] = canonical
    if state is not None:
        if state not in record.get('calibration', {}):
            raise ValueError('This source model has no prediction-band calibration for the receiving state')
        fitted = record['calibration'][state]
        center = estimates['target_specific_thinning']
        output['prediction_interval_90'] = dict(
            state=state, calibration_targets=fitted['n'],
            bounds=[max(0., center-fitted['radius']), min(1., center+fitted['radius'])])
    print(json.dumps(output, indent=2))


def extract(matrix, assignments, roster, mode, out):
    names, values, coverage = observations(matrix, assignments, load(roster)['targets'], mode)
    np.savez_compressed(out, targets=names, values=values)
    dump(out.with_suffix('.json.gz'), dict(coverage=coverage, sha256=file_hash(out), stage=mode))


def train(controls, treated, h1, plan, output):
    with np.load(controls) as c, np.load(treated) as t:
        names = c['targets'].tolist()
        truth = t['values'][index(t['targets'].tolist(), names)]
        model = learn(names, c['values'], truth, load(h1)['shared_retention'])
    dump(
        output,
        dict(
            model=model,
            targets=names,
            training_inputs=[file_hash(controls), file_hash(treated)],
            plan=file_hash(plan),
        ),
    )


def infer(controls, model, out):
    trained = load(model)
    with np.load(controls) as bank:
        names = [t for t in bank['targets'].tolist() if t in trained['targets']]
        responses = bank['values'][index(bank['targets'].tolist(), names)]
    np.savez_compressed(out, targets=names, **predict(names, responses, trained['model']))
    dump(
        out.with_suffix('.json.gz'),
        dict(model=file_hash(model), sha256=file_hash(out), controls=file_hash(controls)),
    )


def score(frozen, treated, output):
    if file_hash(frozen) != load(frozen.with_suffix('.json.gz'))['sha256']:
        raise ValueError('Changed direct-detection forecast')
    with np.load(frozen) as bank, np.load(treated) as observed:
        names = bank['targets'].tolist()
        y = observed['values'][index(observed['targets'].tolist(), names)]
        errors = {method: np.abs(bank[method] - y) for method in bank.files if method != 'targets'}
    draws = np.random.default_rng(301102).integers(len(y), size=(10000, len(y)))
    rows = {}
    for method, e in errors.items():
        delta = e - errors['mixture']
        rows[method] = dict(
            mae=float(e.mean()),
            errors=e.tolist(),
            gain=float(delta.mean()),
            paired_interval=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    dump(
        output, dict(targets=names, methods=rows, forecast=file_hash(frozen), measured=file_hash(treated))
    )


def paired(errors, candidate):
    n = len(errors[candidate])
    draws = np.random.default_rng(301102).integers(n, size=(10000, n))
    rows = {}
    for method, per_target in errors.items():
        gain = per_target - errors[candidate]
        rows[method] = dict(mae=float(per_target.mean()), gain=float(gain.mean()),
                            wins=int((gain > 0).sum()), ties=int((gain == 0).sum()),
                            interval=np.quantile(gain[draws].mean(axis=1), [.025, .975]).tolist())
    return rows


def audit(frozen, treated, source_controls, source_treated, output, complete_loss=False):
    """Compare the registered predictors to two additional direct source-transfer baselines."""
    if file_hash(frozen) != load(frozen.with_suffix('.json.gz'))['sha256']:
        raise ValueError('Changed direct-detection forecast')
    with (np.load(frozen) as forecasts, np.load(treated) as observed,
          np.load(source_controls) as original, np.load(source_treated) as prior):
        targets = forecasts['targets'].tolist()
        measured = observed['values'][index(observed['targets'].tolist(), targets)]
        src_control = original['values'][index(original['targets'].tolist(), targets), -1]
        src_treated = prior['values'][index(prior['targets'].tolist(), targets)]
        methods = {k: forecasts[k] for k in forecasts.files if k != 'targets'}
        methods['source_treated_fraction'] = src_treated
        methods['source_absolute_change'] = np.clip(methods['unchanged'] + src_treated - src_control, 0, 1)
        additional = ['source_treated_fraction', 'source_absolute_change']
        if complete_loss:
            methods['complete_loss'] = np.zeros_like(measured)
            additional.append('complete_loss')
        errors = {method: np.abs(measured - pred) for method, pred in methods.items()}
    dump(output, dict(targets=targets, forecast=file_hash(frozen), measured=file_hash(treated),
         sources=[file_hash(source_controls), file_hash(source_treated)],
         additional_comparators=additional,
         candidate='target_specific_thinning', methods=paired(errors, 'target_specific_thinning')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='stage', required=True)
    for name, args in [
        ('extract', ('matrix', 'assignments', 'roster', 'mode', 'out')),
        ('train', ('controls', 'treated', 'h1', 'plan', 'output')),
        ('infer', ('controls', 'model', 'out')),
        ('score', ('frozen', 'treated', 'output')),
        ('audit', ('frozen', 'treated', 'source_controls', 'source_treated', 'output')),
    ]:
        parser = commands.add_parser(name)
        if name == 'audit':
            parser.add_argument('--complete-loss', action='store_true',
                                help='Also compare complete loss of target RNA detection')
        for arg in args:
            if arg == 'mode':
                parser.add_argument(arg, choices=['controls', 'treated'])
            else:
                parser.add_argument(arg, type=Path)
    single = commands.add_parser('forecast', help='Predict detection from a local untreated-cell histogram')
    single.add_argument('model', type=Path)
    single.add_argument('--state', choices=('cm', 'npc'), help='Add the expanded model’s calibrated 90% band')
    single.add_argument('--target', required=True)
    single.add_argument('--histogram', type=int, nargs='+', required=True,
                        help='Number of untreated cells with 0, 1, 2, ... target molecules')
    opts = vars(p.parse_args())
    {'extract': extract, 'train': train, 'infer': infer, 'score': score, 'forecast': forecast, 'audit': audit
     }[opts.pop('stage')](**opts)
