"""Fit shared recovery weights on six programs before transferring them to a seventh."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scripts.acquire1079 import validate
from scripts.mask1092 import context, recover
from scripts.portability1093 import process, TEAMS
from scripts.response1079 import credit
from scripts.stress1088 import cross_losses, mixture_grid

MEMBERS = ('prior_complete', 'ridge', 'kernel', 'nearest', 'row_mean', 'zero')
TARGETS = ('NadigOConner2024_hepg2', 'NadigOConner2024_jurkat')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit_weights(losses):
    matrices = np.stack(losses)
    reference = matrices[:, -1, -1]
    if np.any(reference <= 0) or not np.isfinite(matrices).all():
        raise ValueError('Need a positive no-change error in every program')
    loss = np.mean(matrices / reference[:, None, None], axis=0)
    # On a unit simplex the squared distance to uniform differs from L2 by a constant.
    size = len(MEMBERS)
    loss += .01 * np.eye(size)
    fit = minimize(lambda w: w @ loss @ w, np.full(size, 1/size),
                   jac=lambda w: 2 * loss @ w, method='SLSQP',
                   constraints={'type':'eq', 'fun':lambda w: w.sum()-1},
                   bounds=[(0., 1.)]*size, tol=1e-12)
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def apply_weights(forecasts, weights):
    return sum(w * forecasts[k] for k,w in zip(MEMBERS, weights, strict=True))


def train(root):
    folder = root/'other'
    sources = json.loads(Path('results/portability1093_issued.json').read_text())
    studies = {}
    for key, meta in sources.items():
        if 'excluded' in meta:
            continue
        profiles = folder/Path(key).with_suffix('.npz')
        forecasts = folder/(Path(key).stem+'_forecast.npz')
        if digest(profiles)!=meta['profile_hash'] or digest(forecasts)!=meta['forecast_hash']:
            raise ValueError('Source file changed')
        with np.load(profiles) as f, np.load(forecasts) as p:
            loss = cross_losses(np.stack([p[k] for k in MEMBERS]), f['profiles'][:,512:])
        studies.setdefault(meta['team'], []).append(loss.mean(0))
    if studies.keys() != TEAMS:
        raise ValueError('Need all source programs')
    losses = {k:np.mean(v, axis=0) for k,v in studies.items()}
    checks = {}
    for held, loss in losses.items():
        w = fit_weights([v for k,v in losses.items() if k != held])
        checks[held] = dict(weights=w.tolist(), mse=w@loss@w, zero=loss[-1,-1],
                            prior=loss[0,0], ridge=loss[1,1])
    return dict(members=MEMBERS, weights=fit_weights(list(losses.values())).tolist(), held=checks)


def issue(root):
    receipt = json.loads(Path('results/transfer1096_weights.json').read_text())
    if receipt != json.loads(json.dumps(train(root))):
        raise ValueError('Training replay changed')
    folder = root/'transfer'
    folder.mkdir(exist_ok=True)
    checkpoint = root/'masked_rna_1092.npz'
    expected = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    validate(checkpoint, expected['bytes'], 'sha256:'+expected['sha256'])
    with np.load(checkpoint) as f:
        panel = np.r_[f['visible'], f['hidden']]
        trained = f['coeff'], f['size'], float(f['scale'])
        labels, _, names, fit = context(root)
        idx = {k:i for i,k in enumerate(names)}
        a,b,priors = fit(np.arange(len(labels)), np.array([idx[k] for k in panel]))
        np.testing.assert_equal(a, f['a'])
        np.testing.assert_equal(b, f['b'])
        np.testing.assert_allclose(priors['complete'], f['basis'], atol=1e-10)
        priors['complete'] = f['basis']
    sources = {}
    for key in TARGETS:
        meta, full = process(root/'acquisition'/(key+'.h5ad'), panel)
        sources[key] = meta
        if full is None:
            continue
        visible = full[:,:512]
        methods = recover(a,b,visible,priors,trained)
        methods['zero'] = np.zeros_like(methods['ridge'])
        methods['training_average'] = np.broadcast_to(b.mean(0), methods['ridge'].shape)
        methods['row_mean'] = np.repeat(np.nanmean(visible, axis=1)[:,None],512,axis=1)
        methods['transfer'] = apply_weights(methods, receipt['weights'])
        profiles = folder/(key+'.npz')
        forecasts = folder/(key+'_forecast.npz')
        np.savez_compressed(profiles, profiles=full)
        np.savez_compressed(forecasts, **methods)
        meta.update(profile_hash=digest(profiles), forecast_hash=digest(forecasts))
    return sources


def compare(loss, names):
    labels, weights = mixture_grid(names, 'transfer')
    scores = ((weights@loss)*weights).sum(1)
    best = scores.argmin()
    mse = loss[names.index('transfer'),names.index('transfer')]
    return dict(single=dict(zip(names, loss.diagonal())), best=labels[best],
                best_mse=scores[best], controls=len(scores), gain_pct=100*(1-mse/scores[best]),
                source_blend=scores[labels.index('ridge 30% + prior_complete 70%')])


def score(root):
    folder = root/'transfer'
    records = json.loads(Path('results/transfer1096_issued.json').read_text())
    if set(records)!=set(TARGETS) or any('excluded' in v for v in records.values()):
        return dict(feasible=False, files=records)
    losses = []
    for key, meta in records.items():
        profiles, forecasts = folder/(key+'.npz'), folder/(key+'_forecast.npz')
        if digest(profiles)!=meta['profile_hash'] or digest(forecasts)!=meta['forecast_hash']:
            raise ValueError('Issued data changed')
        with np.load(profiles) as f, np.load(forecasts) as p:
            y = f['profiles'][:,512:]
            names = p.files
            predictions = np.stack([p[k] for k in names])
        loss = cross_losses(predictions, y).mean(0)
        losses.append(loss)
        meta.update(compare(loss,names), top1={k:credit(y,v) for k,v in zip(names,predictions,strict=True)})
    return dict(summary=compare(np.mean(losses,axis=0), names), files=records)


if __name__ == '__main__':
    phase = {'train':train,'issue':issue,'score':score}[sys.argv[1]]
    print(json.dumps(phase(Path(sys.argv[2])), indent=2, allow_nan=False))
