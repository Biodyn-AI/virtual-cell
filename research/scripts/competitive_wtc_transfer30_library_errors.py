"""Evaluate the original matched-cell forecast separately in each differentiated-state library."""

import argparse
from pathlib import Path

import numpy as np

from competitive_crispri import dump
from competitive_turin import indices
from competitive_wtc_transfer30_sampling import forecast_sizes
from competitive_wtc_transfer30_states_sampling import read_controls


def compare(source, assignments, forecast, observed, out):
    with np.load(forecast) as bank:
        names = bank['targets'].tolist()
        genes, cells, libraries, counts = read_controls(source, assignments, bank['genes'].tolist())
    by_name = {t: [] for t in names}
    library_mae = {}
    with np.load(observed) as native:
        cols = indices(native['genes'].tolist(), genes)
        for suffix in sorted(set(libraries)):
            active = [t for t in names if counts[suffix, t] >= 50]
            sizes = [counts[suffix, t] for t in active]
            fit, _ = forecast_sizes(cells[libraries == suffix], [*sizes, 200], 77432 + int(suffix))
            rx = indices(native['targets_' + suffix].tolist(), active)
            y = native['h1_depth_' + suffix][np.ix_(rx, cols)]
            null = np.abs(y).mean(1)
            errs = np.array([np.abs(y[i] - fit[n]['resampled']).mean() for i, n in enumerate(sizes)])
            for t, base, estimate in zip(active, null, errs):
                by_name[t].append((base, estimate))
            library_mae[suffix] = dict(
                targets=len(active), unchanged=float(null.mean()), resampled=float(errs.mean())
            )
    avg = np.stack([np.mean(by_name[t], axis=0) for t in names])
    d = avg[:, 0] - avg[:, 1]
    draws = np.random.default_rng(77432).integers(len(names), size=(20000, len(names)))
    dump(
        out,
        dict(
            targets=names,
            genes=len(genes),
            within_library=library_mae,
            unchanged=float(avg[:, 0].mean()),
            resampled=float(avg[:, 1].mean()),
            gain=float(d.mean()),
            wins=int((d > 0).sum()),
            ci95=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        ),
    )
    print(out, round(avg[:, 0].mean(), 8), round(avg[:, 1].mean(), 8), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'assignments', 'forecast', 'observed', 'out'):
        cli.add_argument(arg, type=Path)
    compare(**vars(cli.parse_args()))
