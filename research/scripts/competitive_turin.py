"""Use independent WTC11 CRISPRi measurements to calibrate the amplitude of frozen H1 responses."""

import argparse
from collections import Counter
import gzip
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_median import file_hash
from competitive_specificity import paired_excess

TARGETS = ('B2M', 'CHD7', 'GATA4', 'KMT2D', 'SMAD2')
HEADS = ('unchanged', 'conditional', 'liu', 'joint')
SCALES = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)


def downstream(model_genes, pilot_genes, turin_genes, targets):
    """Preserve the model ordering and remove every ambiguous or directly targeted readout."""
    unique = lambda names: {g for g, count in Counter(names).items() if count == 1 and g}
    common = unique(model_genes) & unique(pilot_genes) & unique(turin_genes) - set(targets)
    return [g for g in model_genes if g in common]


def choose_scale(pred, truth):
    if (
        pred.shape != truth.shape
        or not pred.size
        or not np.isfinite(pred).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError('Expected matched, complete calibration effects')
    return min((float(np.abs(truth - scale * pred).mean(axis=1).mean()), scale) for scale in SCALES)


def basis(package, upstream, original, quantile, quantile_seal, spec, out):
    from competitive_wtc11 import freeze as freeze_main
    from competitive_wtc11_quantile import freeze as freeze_quantile

    out.mkdir(parents=True, exist_ok=True)
    targets = sorted(set(load(original)['targets']) | set(TARGETS))
    # Both methods receive the same KOLF-only donor roster for calibration and final inference.
    roster = out / 'roster.txt.gz'
    roster.write_bytes(gzip.compress(('protospacer_ID\n' + '\n'.join(targets) + '\n').encode(), mtime=0))
    freeze_main(package, upstream, roster, spec, out)
    if load(out / 'seal.json.gz')['targets'] != targets:
        raise ValueError('Missing a registered donor intervention')
    freeze_quantile(
        out / 'donors.npz',
        out / 'seal.json.gz',
        quantile,
        quantile_seal,
        package / 'derived/tail_model.npz',
        spec,
        out / 'secondary.npz',
        out / 'secondary.json.gz',
    )


def indices(names, selected):
    if len(names) != len(set(names)):
        raise ValueError('Ambiguous forecast axis')
    lookup = {g: i for i, g in enumerate(names)}
    return [lookup[g] for g in selected]


def calibrate(work, pilot, feature_file, spec, seal):
    if file_hash(work / 'forecasts.npz') != load(work / 'seal.json.gz')['forecasts']:
        raise ValueError('Changed Liu or joint predictions')
    if file_hash(work / 'secondary.npz') != load(work / 'secondary.json.gz')['forecast_sha256']:
        raise ValueError('Changed conditional-median predictions')
    with (
        np.load(work / 'forecasts.npz') as primary,
        np.load(work / 'secondary.npz') as conditional,
        np.load(pilot) as source,
    ):
        names, genes = primary['targets'].tolist(), primary['genes'].tolist()
        if conditional['targets'].tolist() != names or conditional['genes'].tolist() != genes:
            raise ValueError('Secondary forecast axes differ')
        pilot_targets, pilot_genes = source['targets'].tolist(), source['genes'].tolist()
        calibration = [t for t in pilot_targets if t not in TARGETS]
        outputs = downstream(genes, pilot_genes, feature_file.read_text().splitlines(), TARGETS)
        if len(calibration) < 2 or len(outputs) < 100:
            raise ValueError('Insufficient matched calibration targets or genes')
        col = indices(genes, outputs)
        fit_rows = np.ix_(indices(names, calibration), col)
        held_rows = np.ix_(indices(names, TARGETS), col)
        truth = source['h1_depth'][
            np.ix_(indices(pilot_targets, calibration), indices(pilot_genes, outputs))
        ]
        forecasts = {'unchanged': np.zeros((len(TARGETS), len(outputs)))}
        choices = {'unchanged': [float(np.abs(truth).mean(axis=1).mean()), 0.0]}
        for method in HEADS[1:]:
            array = (conditional if method == 'conditional' else primary)[method]
            choices[method] = choose_scale(array[fit_rows], truth)
            forecasts[method] = array[held_rows]
            forecasts[method + '_calibrated'] = choices[method][1] * array[held_rows]
    selected = min(HEADS, key=lambda name: choices[name][0])
    forecasts['selected'] = forecasts[
        'unchanged' if selected == 'unchanged' else selected + '_calibrated'
    ]
    np.savez_compressed(
        work / 'reserved.npz', targets=np.array(TARGETS), genes=np.array(outputs), **forecasts
    )
    dump(
        seal,
        dict(
            selected=selected,
            calibration=choices,
            development=calibration,
            targets=TARGETS,
            genes=len(outputs),
            pilot_sha256=file_hash(pilot),
            plan_sha256=file_hash(spec),
            annotation_sha256=file_hash(feature_file),
            frozen_sha256=file_hash(work / 'reserved.npz'),
            parents={f: file_hash(work / f) for f in ('forecasts.npz', 'secondary.npz')},
        ),
    )


def score(frozen, seal, observations, output):
    receipt = load(seal)
    if file_hash(frozen) != receipt['frozen_sha256']:
        raise ValueError('Changed final forecasts')
    with np.load(frozen) as bank, np.load(observations) as observed:
        targets = observed['targets'].tolist()
        if not set(targets).issubset(TARGETS) or len(targets) < 2 or len(set(targets)) != len(targets):
            raise ValueError('Unexpected Turin intervention labels')
        genes = bank['genes'].tolist()
        truth = observed['effect'][:, indices(observed['genes'].tolist(), genes)].astype(float)
        if not np.isfinite(truth).all():
            raise ValueError('Incomplete measured expression difference')
        idx = indices(bank['targets'].tolist(), targets)
        metrics = {}
        for method in bank.files:
            if method in ('targets', 'genes'):
                continue
            pred = bank[method][idx]
            errors = np.abs(pred - truth).mean(axis=1)
            metrics[method] = dict(
                mae=float(errors.mean()),
                errors=dict(zip(targets, errors)),
                matching_advantage=float(paired_excess(truth, pred).mean()),
            )
    comparisons = {}
    for name in ('unchanged', 'liu_calibrated'):
        gains = np.array([metrics[name]['errors'][t] - metrics['selected']['errors'][t] for t in targets])
        comparisons[name] = dict(mae_reduction=float(gains.mean()), wins=int(np.sum(gains > 0)))
    gate = len(targets) == 5 and all(
        x['mae_reduction'] > 0 and x['wins'] >= 4 for x in comparisons.values()
    )
    dump(
        output,
        dict(
            frozen=receipt['frozen_sha256'],
            observations=file_hash(observations),
            selected=receipt['selected'],
            targets=targets,
            genes=len(genes),
            scores=metrics,
            comparisons=comparisons,
            improved_against_both=gate,
        ),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='stage', required=True)
    for name, fields in (
        ('basis', ('package', 'upstream', 'original', 'quantile', 'quantile_seal', 'spec', 'out')),
        ('calibrate', ('work', 'pilot', 'feature_file', 'spec', 'seal')),
        ('score', ('frozen', 'seal', 'observations', 'output')),
    ):
        child = command.add_parser(name)
        for field in fields:
            child.add_argument(field, type=Path)
    options = vars(parser.parse_args())
    {'basis': basis, 'calibrate': calibrate, 'score': score}[options.pop('stage')](**options)
