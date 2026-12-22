"""Fit an offline CPU classifier to one participant's observed joint pattern codes."""
import os
from pathlib import Path

import numpy as np


ENGINES = ('tabicl', 'tabdpt', 'kumo')


def _kumo(x, labels, query, cache):
    # The hub resolves its cache and connectivity settings on first import.
    os.environ['HF_HUB_CACHE'] = str(cache.resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'
    from huggingface_hub import constants

    if not constants.HF_HUB_OFFLINE or Path(constants.HF_HUB_CACHE).resolve() != cache.resolve():
        raise ValueError('Start Kumo in a fresh offline process with the supplied cache')
    import pandas as pd
    import sdm
    import torch

    def table(frame, kind):
        return sdm.TableTensor.from_pandas(df=frame, stypes={k: kind for k in frame}, device='cpu')

    columns = [f'x{i}' for i in range(x.shape[1])]
    classes = [f'code{i:02d}' for i in range(labels.max()+1)]
    train = table(pd.DataFrame(x, columns=columns), 'numerical')
    held = table(pd.DataFrame(query, columns=columns), 'numerical')
    target = table(pd.DataFrame({'target': np.asarray(classes)[labels]}), 'categorical')
    model = sdm.models.KumoTabular(task='classification', size='large', device='cpu')
    pieces = []
    try:
        with torch.inference_mode():
            model.fit(x=train, y=target, num_estimators=8)
            for start in range(0, len(query), 128):
                frame = model.predict(held[start:start+128]).to_pandas()
                if sorted(frame.columns) != classes:
                    raise ValueError('Different Kumo class columns')
                pieces.append(frame[classes].to_numpy())
    finally:
        model.clear()
    return np.concatenate(pieces)


def _tabicl(x, labels, query, checkpoint):
    from tabicl import TabICLClassifier

    # Hierarchical classification for larger class counts requires caching off.
    model = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, device='cpu',
                             support_many_classes=True, kv_cache=False, n_estimators=8,
                             batch_size=1, use_fa3=False, offload_mode=False, random_state=42, n_jobs=1)
    model.fit(x, labels)
    if not np.array_equal(model.classes_, np.arange(labels.max()+1)):
        raise ValueError('Different TabICL class order')
    return model.predict_proba(query)


def _tabdpt(x, labels, query, checkpoint):
    from tabdpt import TabDPTClassifier

    model = TabDPTClassifier(model_weight_path=str(checkpoint), device='cpu', use_flash=False,
                             compile=False, verbose=False)
    model.fit(x, labels)
    return model.ensemble_predict_proba(query, n_ensembles=8, context_size=len(x), batch_size=128, seed=42)


def predict(engine, x, codes, query, checkpoint):
    """Return 768 unsmoothed distributions in the original 64-code order."""
    x, codes, query = map(np.asarray, (x, codes, query))
    if (engine not in ENGINES or x.shape not in ((128, 6), (128, 7))
            or query.shape != (768, x.shape[1]) or codes.shape != (128,)
            or any(v.dtype.kind not in 'ui' or v.min() < 0 for v in (x, codes, query)) or codes.max() >= 64):
        raise ValueError('Expected a registered classifier, raw counts and 128 six-bit codes')
    classes, labels = np.unique(codes, return_inverse=True)
    output = np.zeros((768, 64), dtype=np.float64)
    if len(classes) == 1:
        output[:, classes[0]] = 1.
        return output
    checkpoint = Path(checkpoint)
    if not (checkpoint.is_dir() if engine == 'kumo' else checkpoint.is_file()):
        raise FileNotFoundError(checkpoint)
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    classifier = {'tabicl': _tabicl, 'tabdpt': _tabdpt, 'kumo': _kumo}[engine]
    raw = classifier(np.log1p(x.astype(float)), labels, np.log1p(query.astype(float)), checkpoint)
    prob = np.asarray(raw, dtype=float)
    if (prob.shape != (len(query), len(classes)) or not (prob.min() >= 0 and prob.max() <= 1)
            or not np.allclose(prob.sum(1), 1., atol=2e-5, rtol=0.)):
        raise ValueError(f'Invalid {engine} class probabilities')
    output[:, classes] = prob / prob.sum(1, keepdims=True)
    return output
