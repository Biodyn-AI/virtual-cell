"""Forecast conditional antibody count CDFs using original pretrained regressors."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scripts.repeat_surface_network import GRID

# A continuous regression draw nearer count k than k+1 is assigned to k.
LOG_CUTOFF = np.log(1.5 + GRID[:-1])


def quantile_cdf(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite predictive quantiles')
    return np.stack([np.searchsorted(np.sort(row), LOG_CUTOFF, side='right') / len(row)
                     for row in values])


def tabdpt(x, y, query, assets):
    from tabdpt import TabDPTRegressor
    from torch import softmax

    model = TabDPTRegressor(model_weight_path=str(assets / 'tabdpt1_3.safetensors'),
                            device='cuda', use_flash=False, compile=False, verbose=False)
    model.fit(x, y)
    estimate = model.predict(query, n_ensembles=8, context_size=len(x), batch_size=256,
                             seed=42, output_type='full')
    bounds = estimate['borders'].cpu().numpy()
    probabilities = softmax(estimate['logits'], dim=-1).cpu().numpy()
    cdf = np.column_stack([np.zeros(len(query)), probabilities.cumsum(axis=1)])
    return np.stack([np.interp(LOG_CUTOFF, bounds, row) for row in cdf])


def tabicl(x, y, query, assets):
    from tabicl import TabICLRegressor

    model = TabICLRegressor(model_path=str(assets / 'tabicl-regressor-v2-20260212.ckpt'),
                            allow_auto_download=False, device='cuda', n_estimators=8, batch_size=4,
                            kv_cache=True, n_jobs=1, use_fa3=False, offload_mode=False, random_state=42)
    model.fit(x, y)
    alphas = ((np.arange(256) + .5) / 256).tolist()
    return np.concatenate([quantile_cdf(model.predict(query[i:i+192], output_type='quantiles',
                                                       alphas=alphas)) for i in range(0, len(query), 192)])


def kumo(x, y, query, assets):
    import pandas as pd
    import sdm
    import torch

    def table(frame):
        return sdm.TableTensor.from_pandas(df=frame, stypes={k: 'numerical' for k in frame},
                                           device='cuda')

    torch.manual_seed(42)
    columns = [f'x{i}' for i in range(x.shape[1])]
    train = table(pd.DataFrame(x, columns=columns))
    target = table(pd.DataFrame({'target': y}))
    future = table(pd.DataFrame(query, columns=columns))
    model = sdm.models.KumoTabular(task='regression', size='large', device='cuda')
    pieces = []
    with torch.inference_mode():
        model.fit(x=train, y=target, num_estimators=8)
        for start in range(0, len(query), 256):
            output = model.predict(future[start:start+256]).to_pandas()
            assert output.columns.tolist() == [f'q{i:03d}' for i in range(1, 1000)]
            pieces.append(quantile_cdf(output.to_numpy()))
    model.clear()
    return np.concatenate(pieces)


def issue(source, destination, engine, assets):
    estimator = {'tabicl': tabicl, 'tabdpt': tabdpt, 'kumo': kumo}[engine]
    with np.load(source) as sample:
        x = np.log1p(sample['x'].astype(float))
        y = sample['y']
        query = np.log1p(sample['query'].astype(float))
        ids = sample['ids']
    forecasts = []
    for target in y.T:
        if np.ptp(target) == 0:
            values = np.tile(target[0] <= GRID[:-1], (len(query), 1))
        else:
            values = estimator(x, np.log1p(target.astype(float)), query, assets)
        forecasts.append(values)
    cdf = np.stack(forecasts, axis=1).clip(0, 1).astype('float32')
    if not np.isfinite(cdf).all() or np.any(np.diff(cdf) < -1e-5):
        raise ValueError('Invalid predicted distribution')
    np.savez_compressed(destination, ids=ids, cdf=cdf,
                        source=hashlib.sha256(source.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', choices=['tabdpt', 'tabicl', 'kumo'])
    parser.add_argument('inputs', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('assets', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for source in sorted(args.inputs.glob('*.npz')):
        dest = args.out / source.name
        if dest.exists():
            with np.load(dest) as saved:
                assert saved['source'] == hashlib.sha256(source.read_bytes()).hexdigest()
            continue
        issue(source, dest, args.engine, args.assets)
        print(args.engine, source.stem, flush=True)
