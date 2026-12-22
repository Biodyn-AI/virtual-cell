"""Estimate local fit quality by predicting each of 128 calibration rows out of fold."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np


def predict(x, y, estimator):
    if (x.shape != (128, 7) or y.shape != (128, 6)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))):
        raise ValueError('Require exactly 128 paired rows of counts')
    forecasts = []
    for group in range(4):
        held = np.arange(128) // 32 == group
        cdf = estimator(x[~held], y[~held], x[held])
        if (cdf.shape != (32, 6, 64) or not (cdf.min() >= 0 and cdf.max() <= 1
                                             and np.diff(cdf).min() >= -1e-5)):
            raise ValueError('Invalid held-block CDF')
        forecasts.append(cdf)
    return np.concatenate(forecasts).astype(np.float32)


def run_fold(model, train, response, queries):
    """Use a smaller ensemble for tuning. The final eight-estimator fits are unchanged."""
    if len(queries) != 32:
        raise ValueError('Wrong validation fold')
    try:
        model.fit(x=train, y=response, num_estimators=2)
        output = model.predict(queries)
        if output.numerical_columns != tuple(f'q{i:03d}' for i in range(1, 1000)):
            raise ValueError('Changed Kumo quantiles')
        return [output]
    finally:
        model.clear()


def run(roster, output, limit):
    import torch
    from scripts import repeat_surface_fast as cpu

    # Run inside the archived offline CPU environment. Replace just the fixed
    # query batch size and number of estimators in this single-worker process.
    torch.set_num_threads(2)
    if "device='cpu'" not in Path(cpu.__file__).read_text():
        raise ValueError('Require the archived CPU backend')
    model = cpu.Regressor()
    output.mkdir(exist_ok=True, parents=True)
    records = json.loads(roster.read_bytes())
    for name in sorted(records)[:limit]:
        start = time.monotonic()
        path = roster.parent / 'paired' / name
        source = sha256(path.read_bytes()).hexdigest()
        if path.name != name or source != records[name]:
            raise ValueError('Changed reference inputs')
        dest = output / name
        if dest.exists():
            raise FileExistsError(dest)
        with np.load(path) as sample, patch.object(cpu, 'run_model', run_fold):
            if set(sample.files) != {'x', 'y', 'reference_ids'}:
                raise ValueError('Paired rows only')
            cdf = predict(sample['x'], sample['y'], model.predict)
            with dest.open('xb') as f:
                np.savez_compressed(f, cdf=cdf, ids=sample['reference_ids'], source=source)
        print(name, round(time.monotonic() - start, 2), sha256(dest.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('roster', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--limit', type=int)
    args = cli.parse_args()
    run(args.roster, args.output, args.limit)
