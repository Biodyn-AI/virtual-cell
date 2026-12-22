"""Issue original TabICLv2 and TabDPT division-risk forecasts, observing one clock at a time."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def issue(folder, predictor, checkpoint, device, cutoff=48):
    import torch

    torch.set_num_threads(2)
    with np.load(folder/'pilot.npz') as pilot, np.load(folder/'query.npz') as query:
        assert set(query.files) == {'x','field','key'}
        x, y = pilot['x'], (pilot['lag'] > 0).astype(int)
        q, keys, fields = query['x'], query['key'], query['field']
    assert np.max(x[:,0]) <= cutoff-2 and np.min(q[:,0]) >= cutoff
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if predictor == 'tabdpt':
        from tabdpt import TabDPTClassifier
        assert digest == '97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb'
        model = TabDPTClassifier(model_weight_path=str(checkpoint), device=device, use_flash=False,
                                 compile=False, verbose=False)
    else:
        from tabicl import TabICLClassifier
        assert digest == 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
        model = TabICLClassifier(model_path=str(checkpoint), allow_auto_download=False,
                                 n_estimators=8, device=device, batch_size=4, use_fa3=False,
                                 offload_mode=False, random_state=42, n_jobs=1)
    rng = np.random.default_rng(20261214)
    # Use a fixed common pilot context, selected without labels. The complete pilot
    # remains available to the larger nonparametric comparators.
    rows = np.sort(rng.choice(len(y), size=min(len(y),1536), replace=False))
    model.fit(x[rows], y[rows])
    offered = np.zeros(len(q), dtype=float)
    for clock in np.unique(q[:,0]):
        ids = np.flatnonzero(q[:,0] == clock)
        for start in range(0, len(ids), 1024):
            chunk = ids[start:start+1024]
            if predictor == 'tabdpt':
                probs = model.ensemble_predict_proba(q[chunk], n_ensembles=8, context_size=len(rows),
                                                     batch_size=384, seed=42)
            else:
                probs = model.predict_proba(q[chunk])
            offered[chunk] = probs[:,1]
        print(predictor, folder.name, clock, len(ids), flush=True)
    assert np.all((0 <= offered) & (offered <= 1))
    with (folder/(predictor+'.npz')).open('xb') as stream:
        np.savez_compressed(stream, field=fields, key=keys, contexts=rows, weights=digest, prob=offered)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('predictor', choices=['tabdpt','tabicl'])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--cutoff',type=int,choices=(48,72),default=48)
    cli = parser.parse_args()
    issue(cli.folder, cli.predictor, cli.checkpoint, cli.device, cli.cutoff)
