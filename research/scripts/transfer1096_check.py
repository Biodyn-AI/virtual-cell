"""Replay the Nadig benchmark from issued arrays, independently of residual cross-products."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts.predict_rna1104 import forecast
from scripts.transfer1096 import digest


def point_losses(y,p):
    return np.array([np.mean((u[np.isfinite(u)]-v[np.isfinite(u)])**2) for u,v in zip(y,p,strict=True)])


def retrieval(y,p):
    cols = np.isfinite(y).all(0)
    def center(x):
        z = x[:,cols]-np.mean(x[:,cols],axis=1,keepdims=True)
        return z/np.maximum(np.sqrt((z*z).sum(1,keepdims=True)),1.e-12)
    similarity = center(p)@center(y).T
    ties = similarity.max(1,keepdims=True)-similarity<=1.e-10
    return (ties.diagonal()/ties.sum(1)).mean()


def gains(candidate,reference):
    avg = np.array([[x.mean() for x in group] for group in (candidate,reference)])
    gains_after = []
    for i,parts in enumerate(zip(candidate,reference,strict=True)):
        pair = np.stack(parts)
        after = (pair.sum(1,keepdims=True)-pair)/(pair.shape[1]-1)
        updated = after+avg.sum(1,keepdims=True)-avg[:,[i]]
        gains_after.extend(100*(1-updated[0]/updated[1]))
    return dict(pct=100*(1-avg[0].mean()/avg[1].mean()),omission_range=[min(gains_after),max(gains_after)])


def check(root):
    report = json.loads(Path('results/transfer1096.json').read_text())
    weights = json.loads(Path('results/transfer1096_weights.json').read_text())['weights']
    model = root/'masked_rna_1092.npz'
    with np.load(model) as f:
        visible,hidden = f['visible'],f['hidden']
    scores,files,losses = [],{},{}
    for key,entry in report['files'].items():
        folder = root/'transfer'
        raw,path = folder/(key+'.npz'),folder/(key+'_forecast.npz')
        assert digest(raw)==entry['profile_hash'] and digest(path)==entry['forecast_hash']
        with np.load(raw) as f, np.load(path) as p:
            x,y = np.split(f['profiles'],2,axis=1)
            methods = {k:p[k] for k in p.files}
        base = [k for k in methods if k!='transfer']
        keep = np.isfinite(y).all(0)
        assert keep.sum()==entry['hidden']
        # Reconstruct each pair prediction explicitly before taking squared errors.
        scores_one = {}
        for k in base:
            scores_one[k] = point_losses(y,methods[k]).mean()
        for a,b in combinations(base,2):
            left,right = methods[a][:,keep],methods[b][:,keep]
            for i in range(1,10):
                estimate = (left*i+right*(10-i))/10
                scores_one[f'{a} {i*10}% + {b} {100-i*10}%'] = np.mean((estimate-y[:,keep])**2)
        assert len(scores_one)==entry['controls'] and min(scores_one,key=scores_one.get)==entry['best']
        np.testing.assert_allclose(min(scores_one.values()),entry['best_mse'],atol=1.e-14,rtol=0.)
        scores.append(scores_one)
        methods['source_blend'] = .7*methods['prior_complete']+.3*methods['ridge']
        methods['blend_without_external'] = .7*methods['prior_training_only']+.3*methods['ridge']
        for k,pred in methods.items():
            loss = point_losses(y,pred)
            losses.setdefault(k,[]).append(loss)
            if k in entry['single']:
                np.testing.assert_allclose(loss.mean(),entry['single'][k],atol=1.e-14,rtol=0.)
                np.testing.assert_allclose(retrieval(y,pred),entry['top1'][k],atol=1.e-14,rtol=0.)
        diff = 0.
        for j in [0,len(x)//2,len(x)-1]:
            row = {k:v for k,v in zip(visible,x[j],strict=True) if np.isfinite(v)}
            pred = forecast(model,row,weights)
            for k,output in [('fixed_complete','fixed'),('transfer','transfer'),('source_blend','source_blend')]:
                diff = max(diff,float(np.max(np.abs(methods[k][j]-[pred[output][g] for g in hidden]))))
        assert diff<1.e-10
        files[key] = dict(max_cli_diff=diff,top1_source_blend=retrieval(y,methods['source_blend']),
                          no_external=losses['blend_without_external'][-1].mean())
    combined = {k:np.mean([s[k] for s in scores]) for k in scores[0]}
    assert min(combined,key=combined.get)==report['summary']['best']
    np.testing.assert_allclose(min(combined.values()),report['summary']['best_mse'],atol=1.e-14,rtol=0.)
    return dict(files=files,controls=len(combined),
                transfer={k:gains(losses['transfer'],losses[k]) for k in ['source_blend','ridge','fixed_complete','zero']},
                external=gains(losses['source_blend'],losses['blend_without_external']))


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2,allow_nan=False))
