"""Apply the frozen quantitative H1 forecasts to eight independently measured stem-cell knockouts."""

import argparse
from pathlib import Path

import numpy as np

from competitive_arc_reference_external_cells import read_profiles
from competitive_crispri import dump, load
from competitive_median import file_hash
from predict_competitive_quantile import forecast


def evaluate(archive, work, results):
    seal = load(results / 'competitive_quantile_frozen.json.gz')
    if file_hash(work / 'quantile_fit.npz') != seal['model_sha256']:
        raise ValueError('Released H1 fit changed')
    with (
        np.load(work / 'quantile_fit.npz') as fit,
        np.load(archive / 'outputs/tail_model.npz') as tail,
        np.load(archive / 'outputs/tail.npz') as sig,
    ):
        genes = fit['genes'].tolist()
        if sig['genes'].tolist() != genes:
            raise ValueError('Source forecast gene axis differs')
        test = sig['test_targets'].tolist()
        reproduced = forecast(fit, tail, sig['test'], test)
        with np.load(work / 'quantile_forecasts.npz') as frozen:
            if test != frozen['targets'].tolist() or not np.array_equal(reproduced, frozen['selected']):
                raise ValueError('H1 inference differs from the sealed predictions')
        names = sig['external_targets'].tolist()
        pred = forecast(fit, tail, sig['external'], names) - fit['control']
    with np.load(archive / 'outputs/quantitative.npz') as liu:
        if names != liu['external_targets'].tolist() or genes != liu['genes'].tolist():
            raise ValueError('Fixed bilinear forecasts use different axes')
        methods = dict(conditional=pred, unchanged=np.zeros_like(pred), calibrated_liu=liu['external_liu'])
    metrics = {}
    for file in sorted((archive / 'raw/keshet_means').glob('*.tsv.gz')):
        if file.stem.split('_')[0] not in ('primed', 'naive'):
            continue
        name = file.name.removesuffix('.tsv.gz')
        observed = read_profiles(file, genes, names)
        keep = np.isfinite(observed).all(axis=0)
        if not np.any(keep):
            raise ValueError(f'Missing matched targets for {name}')
        metrics[name] = {}
        for label, model in methods.items():
            errors = np.abs(model[:, keep] - observed[:, keep]).mean(axis=1)
            metrics[name][label] = dict(
                mae=float(errors.mean()), by_target_mae=errors.tolist(), genes=int(keep.sum())
            )
    if len(metrics) != 6:
        raise ValueError(f'Expected six replicate/state profiles, found {list(metrics)}')
    dump(
        results / 'competitive_quantile_external.json.gz',
        dict(
            targets=names,
            scores=metrics,
            h1_portable_forecasts_reproduced=len(test),
            model_sha256=seal['model_sha256'],
        ),
    )
    print({k: {m: round(v['mae'], 5) for m, v in group.items()} for k, group in metrics.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive', 'work', 'results'):
        parser.add_argument(key, type=Path)
    opts = parser.parse_args()
    evaluate(opts.archive, opts.work, opts.results)
