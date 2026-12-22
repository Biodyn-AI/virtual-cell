"""Learn how perturbation-specific RNA patterns transfer between human iPSC studies."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_pluripotent import identification, row_correlations


def coefficients(source, truth, shrinkage):
    # Shrink gene-specific cross-lab slopes toward the shared source-to-recipient unit conversion.
    x, y = source - source.mean(axis=0), truth - truth.mean(axis=0)
    variance = np.sum(x * x, axis=0)
    covariance = np.sum(x * y, axis=0)
    scale = covariance.sum() / max(variance.sum(), 1.0e-12)
    prior = shrinkage * max(np.median(variance), 1.0e-12)
    slopes = np.divide(
        covariance + scale * prior,
        variance + prior,
        out=np.full_like(variance, scale),
        where=variance + prior > 0,
    )
    return slopes


def transfer(source, truth, query, shrinkage):
    return truth.mean(axis=0) + (query - source.mean(axis=0)) * coefficients(source, truth, shrinkage)


def candidates(source, truth, query, downstream):
    mean = truth.mean(axis=0)
    x, q = source - source.mean(axis=0), query - source.mean(axis=0)
    scalar = np.sum(x[:, downstream] * (truth - mean)[:, downstream]) / np.sum(x[:, downstream] ** 2)
    direct = mean + scalar * q
    yield 'mean', np.broadcast_to(mean, direct.shape)
    yield 'direct_donor', direct
    # Transfer an intervention through its KOLF signature. The target-to-target similarity
    # excludes all registered target genes. Development data alone determine the units.
    feature_scale = np.maximum(x[:, downstream].std(axis=0), 0.02) ** 0.5
    train_features = x[:, downstream] / feature_scale
    query_features = q[:, downstream] / feature_scale
    train_gram = train_features @ train_features.T
    normalizer = max(1.0e-12, np.mean(np.diag(train_gram)))
    train_gram /= normalizer
    query_gram = query_features @ train_features.T / normalizer
    eig, vectors = np.linalg.eigh(train_gram)
    projections = {
        ridge: ((query_gram @ vectors) / (np.maximum(eig, 0.0) + ridge)) @ vectors.T
        for ridge in (0.1, 1.0, 10.0)
    }
    for ridge, weights in projections.items():
        yield f'kernel_{ridge}', mean + weights @ (truth - mean)
    for strength in (10.0, 100.0, 1000.0):
        base = transfer(source, truth, query, strength)
        yield f'gene_slopes_{strength}', base
        fitted = transfer(source, truth, source, strength)
        residual = truth - fitted
        for ridge, weights in projections.items():
            yield f'gene_slopes_{strength}_plus_kernel_{ridge}', base + weights @ residual


def partition(path, registry, subset):
    with np.load(path, allow_pickle=False) as archive:
        names = archive['targets'].tolist()
        if (
            archive['genes'].tolist() != registry['genes']
            or len(names) != len(set(names))
            or not set(names).issubset(subset)
        ):
            raise ValueError(f'Unexpected axes in {path.name}')
        values = archive['effect'].astype(float)
    return names, values


def seal(scratch, output):
    reg = load(output / 'competitive_expanded_split.json')
    targets, genes = reg['targets'], reg['genes']
    source_names, source = partition(scratch / 'source.npz', reg, targets)
    if source_names != targets or not np.isfinite(source).all():
        raise ValueError('Missing source values within registered KOLF axes')
    lookup = {g: i for i, g in enumerate(targets)}
    tr, train_y = partition(scratch / 'development.npz', reg, reg['splits']['development'])
    val, val_y = partition(scratch / 'validation.npz', reg, reg['splits']['validation'])
    keep = np.isfinite(train_y).all(axis=0) & np.isfinite(val_y).all(axis=0)
    genes_used = np.asarray(genes)[keep]
    downstream = ~np.isin(genes_used, targets)
    train_y, val_y = train_y[:, keep], val_y[:, keep]
    train_x = source[[lookup[g] for g in tr]][:, keep]
    test = reg['splits']['test']
    query = source[[lookup[g] for g in val + test]][:, keep]
    mean = train_y.mean(axis=0)
    centered = (val_y - mean)[:, downstream]
    ledger, winner, best, bank = {}, None, -np.inf, {}
    for name, pred in candidates(train_x, train_y, query, downstream):
        deviation = pred[: len(val)] - mean
        correlation = float(row_correlations(centered, deviation[:, downstream]).mean())
        # Scale only the perturbation-specific component. This preserves its Pearson correlation.
        losses = {
            gain: float(np.mean(np.abs((mean + gain * deviation - val_y)[:, downstream])))
            for gain in (0.25, 0.5, 0.75, 1.0, 1.25)
        }
        gain = min(losses, key=losses.get)
        ledger[name] = dict(centered_correlation=correlation, gain=gain, validation_mae=losses[gain])
        final = np.zeros((len(test), len(genes)), np.float32)
        final[:, keep] = mean + gain * (pred[len(val) :] - mean)
        if name in ('mean', 'direct_donor', 'kernel_1.0', 'gene_slopes_100.0'):
            bank[name] = final
        if correlation > best:
            best, winner, bank['selected'] = correlation, name, final
    location = scratch / 'expanded_bank.npz'
    np.savez_compressed(location, targets=np.asarray(test), genes=genes, **bank)
    dump(
        output / 'competitive_expanded_frozen.json.gz',
        dict(
            selected=winner,
            choices=ledger,
            gene_indices=np.flatnonzero(keep).tolist(),
            development=tr,
            validation=val,
            test=test,
            bank_sha256=hashlib.sha256(location.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256((scratch / 'source.npz').read_bytes()).hexdigest(),
        ),
    )
    print('selected', winner, 'validation', best, 'development', len(tr), 'validation', len(val), flush=True)


def evaluate(scratch, output, liu):
    reg = load(output / 'competitive_expanded_split.json')
    model = load(output / 'competitive_expanded_frozen.json.gz')
    frozen_liu = load(output / 'competitive_expanded_liu_frozen.json.gz')

    def read_bank(path, checksum):
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError('Forecast bank has changed')
        with np.load(path, allow_pickle=False) as f:
            if f['targets'].tolist() != model['test'] or f['genes'].tolist() != reg['genes']:
                raise ValueError('Predictor axes do not agree')
            return {k: f[k] for k in f.files if k not in ('targets', 'genes')}

    ours = read_bank(scratch / 'expanded_bank.npz', model['bank_sha256'])
    refs = read_bank(liu, frozen_liu.get('bank_sha256') or frozen_liu['sha256'])
    calibrator = load(output / 'competitive_expanded_calibrated_frozen.json.gz')
    ours['calibrated'] = read_bank(scratch / 'expanded_calibrated.npz', calibrator['bank_sha256'])['selected']
    names, truth = partition(scratch / 'test.npz', reg, model['test'])
    tr, train_y = partition(scratch / 'development.npz', reg, model['development'])
    if tr != model['development']:
        raise ValueError('Development mean must use the original training interventions')
    mask = np.zeros(len(reg['genes']), bool)
    mask[model['gene_indices']] = True
    mask &= ~np.isin(reg['genes'], reg['targets']) & np.isfinite(truth).all(axis=0)
    truth = truth[:, mask]
    mean = train_y[:, mask].mean(axis=0)
    indices = [model['test'].index(t) for t in names]
    rows, scores = {}, {}
    for key, predictions in {**ours, **{'ref_' + k: v for k, v in refs.items()}}.items():
        pred = predictions[indices][:, mask].astype(float)
        if np.any(~np.isfinite(pred)):
            raise ValueError(f'Nonfinite predictions from {key}')
        # Match the float32 storage precision of the forecasts to give the constant
        # development-mean control an exactly zero intervention-specific signal.
        baseline = mean.astype(np.float32).astype(float)
        centered = row_correlations(truth - baseline, pred - baseline)
        raw = row_correlations(truth, pred)
        mae = np.mean(np.abs(truth - pred), axis=1)
        rows[key] = np.stack([centered, raw, mae], axis=1)
        scores[key] = dict(
            centered=float(centered.mean()),
            correlation=float(raw.mean()),
            mae=float(mae.mean()),
            retrieval=identification(truth - baseline, pred - baseline),
            per_target=rows[key].tolist(),
        )
    rng = np.random.default_rng(40971)
    draw = rng.integers(len(names), size=(5000, len(names)))
    for key, obs in rows.items():
        diff = rows['selected'] - obs
        scores[key]['paired_interval_selected_minus_method'] = np.quantile(
            diff[draw].mean(axis=1), [0.025, 0.975], axis=0
        ).tolist()
    strong = np.array([calibrator['donor_rms'][t] >= calibrator['donor_rms_cutoff'] for t in names])
    for key, obs in rows.items():
        scores[key]['donor_strength_groups'] = {
            label: dict(n=int(take.sum()), means=obs[take].mean(axis=0).tolist())
            for label, take in [('high', strong), ('other', ~strong)]
        }
        scores[key]['paired_interval_calibrated_minus_method'] = np.quantile(
            (rows['calibrated'] - obs)[draw].mean(axis=1), [0.025, 0.975], axis=0
        ).tolist()
    dump(
        output / 'competitive_expanded_scores.json.gz',
        dict(
            targets=names,
            genes=int(mask.sum()),
            ordered_metrics=['centered', 'correlation', 'mae'],
            scores=scores,
            frozen=model['bank_sha256'],
            reference_frozen=hashlib.sha256(liu.read_bytes()).hexdigest(),
        ),
    )
    print(
        len(names),
        int(mask.sum()),
        [(k, round(v['centered'], 4), round(v['mae'], 5)) for k, v in scores.items()],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    parser.add_argument('scratch', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--liu-bank', type=Path)
    args = parser.parse_args()
    if args.stage == 'freeze':
        seal(args.scratch, args.results)
    else:
        if args.liu_bank is None:
            parser.error('--liu-bank is required for a matched final comparison')
        evaluate(args.scratch, args.results, args.liu_bank)
