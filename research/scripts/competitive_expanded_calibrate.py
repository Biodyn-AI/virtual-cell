"""Calibrate absolute and intervention-specific transfer from KOLF without observing final Feng outcomes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load
from competitive_expanded import coefficients, partition
from competitive_pluripotent import row_correlations


def build(scratch, results):
    reg = load(results / 'competitive_expanded_split.json')
    root = load(results / 'competitive_expanded_frozen.json.gz')
    targets, genes = reg['targets'], reg['genes']
    source_names, x = partition(scratch / 'source.npz', reg, targets)
    train, y = partition(scratch / 'development.npz', reg, reg['splits']['development'])
    val, vy = partition(scratch / 'validation.npz', reg, reg['splits']['validation'])
    index = {t: i for i, t in enumerate(source_names)}
    cols = root['gene_indices']
    use = ~np.isin(np.asarray(genes)[cols], targets)
    xt = x[[index[t] for t in train]][:, cols]
    query = x[[index[t] for t in val + reg['splits']['test']]][:, cols]
    y, vy = y[:, cols], vy[:, cols]
    ym = y.mean(axis=0)
    target = (vy - ym)[:, use]
    delta = query - xt.mean(axis=0)
    sig = np.maximum(xt.std(axis=0), 0.02)
    prior = root['choices'][root['selected']]['gain'] * coefficients(xt, y, 10.0)
    learned = delta * prior
    # Each shaped signature is fit to Feng-scale development dispersion before mixing.
    expected_rms = max(1e-12, np.sqrt(np.mean(learned[: len(val), use] ** 2)))
    grid, best, winner = {}, -np.inf, None
    for center in (0.0, 0.5, 1.0):
        base = query - center * xt.mean(axis=0)
        for threshold in (0.0, 0.5, 1.0):
            shaped = np.sign(base) * np.maximum(0.0, np.abs(base) - threshold * sig)
            scaled = shaped * (expected_rms / max(1e-12, np.sqrt(np.mean(shaped[: len(val), use] ** 2))))
            for mix in (0.0, 0.5):
                deviation = (1 - mix) * scaled + mix * learned
                score = float(row_correlations(target, deviation[: len(val), use]).mean())
                name = f'center{center}_threshold{threshold}_slopes{mix}'
                grid[name] = score
                if score > best:
                    best, winner, selected = score, name, deviation
    gains = (0.25, 0.5, 0.75, 1.0, 1.25, 2.0)
    losses = [float(np.mean(np.abs((ym + a * selected[: len(val)] - vy)[:, use]))) for a in gains]
    gain = gains[int(np.argmin(losses))]
    predictions = np.zeros((len(root['test']), len(genes)), dtype=np.float32)
    predictions[:, cols] = ym + gain * selected[len(val) :]
    location = scratch / 'expanded_calibrated.npz'
    np.savez_compressed(location, targets=root['test'], genes=genes, selected=predictions)
    cutoff = np.quantile(np.sqrt(np.mean((xt[:, use] - xt.mean(axis=0)[use]) ** 2, axis=1)), 0.75)
    strength = np.sqrt(np.mean(delta[len(val) :, use] ** 2, axis=1))
    dump(
        results / 'competitive_expanded_calibrated_frozen.json.gz',
        dict(
            selected=winner,
            choices=grid,
            gain=gain,
            validation_mae=losses,
            donor_rms_cutoff=float(cutoff),
            donor_rms=dict(zip(root['test'], strength.tolist())),
            bank_sha256=hashlib.sha256(location.read_bytes()).hexdigest(),
        ),
    )
    print(winner, best, gain, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scratch', type=Path)
    cli.add_argument('results', type=Path)
    args = cli.parse_args()
    build(args.scratch, args.results)
