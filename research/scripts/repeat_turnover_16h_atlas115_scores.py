"""Score the two independently measured 16-hour protein panels with matched equal-input forecasts."""
from collections import Counter
import inspect
import io
from itertools import product
import json
from math import comb
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_receivers import verify_issue
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def replicates(n):
    return Counter(tuple(draw.count(i) for i in range(n)) for draw in product(range(n),repeat=n))


def observed_errors(cultures,weights,pred):
    columns=np.repeat(np.arange(len(weights)),weights);measured=cultures[:,columns]
    seen=np.isfinite(measured).any(1);target=np.nanmedian(measured[seen],axis=1)
    return seen,target,np.abs(pred[seen]-target[:,None])


def missing_bounds(target,pred):
    """Bounds on complete-enrollment MAE gain for each reference versus the nominee."""
    seen=np.isfinite(target);known=np.abs(target[seen,None]-pred[seen])
    total=(known[:,1:]-known[:,:1]).sum(0)
    # All predictions lie within [0,1]. Each missing gene's pairwise loss advantage
    # spans both signs of their distance, attained at the two interval boundaries.
    limits=np.abs(pred[~seen,1:]-pred[~seen,:1]).sum(0)
    return np.column_stack((total-limits,total+limits))/len(target)


def culture_signs(panels, methods):
    """Test a positive median paired MAE gain across independent cultures."""
    nominee = methods[0]
    comparators = {}
    for method in methods[1:]:
        differences = [panel[method] - panel[nominee] for panel in panels if method in panel]
        better = sum(gain > 1e-12 for gain in differences)
        worse = sum(gain < -1e-12 for gain in differences)
        informative = better + worse
        # Conditional on untied cultures, the marginal null permits at most
        # probability 1/2 of a win. The upper binomial tail remains exact at n=2 or 3.
        upper = sum(comb(informative, k) for k in range(better, informative + 1))
        comparators[method] = dict(better=better, worse=worse, tied=len(differences) - informative,
            missing=len(panels) - len(differences), one_sided_p=upper / 2**informative)
    return dict(comparators=comparators, all_competitors_p=max(v['one_sided_p'] for v in comparators.values()))


def bootstrap(cultures,pred,draws,modes,seed):
    rng=np.random.default_rng(seed);n=cultures.shape[1];r=replicates(n);answer={}
    for mode in modes:
        if mode=='conditional':counts={(1,)*n:draws}
        else:
            weights=np.array(list(r.values()));expected=draws*weights/weights.sum()
            assigned=np.floor(expected).astype(int);extra=draws-assigned.sum()
            assigned[np.argsort(-(expected-assigned),kind='stable')[:extra]]+=1
            counts=dict(zip(r,assigned))
        # High-resolution family-tail inference only needs the reselected
        # minimum. Keep the whole paired distribution for ordinary intervals.
        sampled=np.empty((draws,pred.shape[1]-1)) if draws<=10000 else None
        smallest=np.empty(draws);offset=0
        for mult,n_draw in counts.items():
            mask,t,errors=observed_errors(cultures,mult,pred)
            if not len(t):raise ValueError('A whole-culture resample has no observed protein')
            gains=errors[:,1:]-errors[:,:1];probs=np.full(len(t),1./len(t))
            for start in range(0,n_draw,64):
                size=min(64,n_draw-start)
                freq=rng.multinomial(len(t),probs,size=size)
                batch=freq@gains/len(t)
                if sampled is not None:sampled[offset:offset+size]=batch
                smallest[offset:offset+size]=batch.min(1);offset+=size
        q=np.quantile(sampled,[.025,.975],axis=0).T.tolist() if sampled is not None else None
        answer[mode]=dict(draws=draws,strongest_interval95=np.quantile(smallest,[.025,.975]).tolist(),gain_interval95=q,
            family_lower_quantile=float(np.quantile(smallest,.05/(115*116))) if draws>=1000000 else None,
            nonpositive_against_strongest=int(np.sum(smallest<=0)),resamples=[dict(counts=list(k),draws=int(v)) for k,v in counts.items()])
    return answer


def bank_metrics(cultures,pred,methods,draws):
    if not len(cultures):return dict(enrolled=0,observed=0)
    if not np.isfinite(pred).all() or pred.min()<0 or pred.max()>1:raise ValueError('Invalid issued fraction')
    n=cultures.shape[1];seen,t,err=observed_errors(cultures,(1,)*n,pred)
    if not len(t):return dict(enrolled=len(cultures),observed=0)
    ref=np.full(len(cultures),np.nan);ref[seen]=t
    def metrics(p,y,e):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');rho=float(spearmanr(p,y).statistic) if len(y)>1 else float('nan')
        return dict(mae=float(e.mean()),signed_error=float((p-y).mean()),spearman=rho if np.isfinite(rho) else None)
    all_scores={m:metrics(pred[seen,j],t,err[:,j]) for j,m in enumerate(methods)}
    avg=err.mean(0);best=int(np.argmin(avg[1:]))+1
    slices={}
    for label,columns in [('culture_'+str(i),[i]) for i in range(n)]+[('leave_out_'+str(i),[k for k in range(n) if k!=i]) for i in range(n)]:
        m,y,e=observed_errors(cultures[:,columns],[1]*len(columns),pred);summaries=e.mean(0) if len(y) else []
        slices[label]=dict(observed=len(y),mae=dict(zip(methods,np.asarray(summaries).tolist())))
    bounds=missing_bounds(ref,pred)
    signs=culture_signs([slices['culture_'+str(i)]['mae'] for i in range(n)],methods)
    return dict(observed=len(t),enrolled=len(cultures),fully_measured=int(np.isfinite(cultures).all(1).sum()),score=all_scores,
        nominee=methods[0],strongest=methods[best],gain=float(avg[best]-avg[0]),by_culture=slices,
        exact_culture_signs=signs,
        full_enrollment_gain_bounds=dict(zip(methods[1:],bounds.tolist())),
        strongest_full_enrollment_gain_bounds=bounds.min(0).tolist(),
        uncertainty=bootstrap(cultures,pred,draws,('conditional','culture_and_gene'),115))


def metrics_program():
    implementation='import json,sys,io,warnings\nfrom itertools import product\nfrom collections import Counter\nfrom math import comb\nimport numpy as np\nfrom scipy.stats import spearmanr\n'
    implementation+='\n'.join(inspect.getsource(item) for item in (replicates,observed_errors,missing_bounds,culture_signs,bootstrap,bank_metrics))
    return implementation+"""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
 print(json.dumps(bank_metrics(b['y'],b['pred'],b['names'].tolist(),int(b['draws'])),allow_nan=False))
"""


def score(studies,backup,repo):
    root,proof=verify_issue(studies,backup);adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    natives={};sources={}
    for g in ('boston','colorado'):
        p=root/'outcomes'/(g+'.npz');r=json.loads(p.with_suffix('.json').read_text());checked(p,r['outcome'])
        if r['issue_release']!=proof['release']:raise ValueError('Prediction issue changed')
        with np.load(p) as b:natives[g]=(b['ids'],b['old_fraction'],b['cultures'].tolist())
        sources[g]=dict(receipt=digest(p.with_suffix('.json')),target=digest(p))
    implementation=metrics_program()
    slices={};primary={}
    for cohort,file in [('primary','primary.npz'),('full_conventional','conventional.npz')]:
        with np.load(root/file) as b: ids=b['ids'];names=b['names'];pred=b['values']
        if names[0]!='nominee':raise ValueError('Different designated rule')
        matrices={}
        for g,(genes,matrix,_) in natives.items():
            pos={v:i for i,v in enumerate(genes)};matrices[g]=matrix[[pos[s] for s in ids]]
        common=np.logical_and.reduce([np.isfinite(v).any(1) for v in matrices.values()])
        for g,m in matrices.items():
            for kind,mask in [('native',np.ones(len(ids),bool)),('common',common)]:
                label='/'.join([cohort,g,kind]);part=dict(y=m[mask],pred=pred[mask],names=names)
                panel=json.loads(remote(adapter,implementation,'metrics',stream_packet(**part,draws=4096)))
                # Independently recompute point MAE with a different per-gene loop.
                if panel['observed']:
                    valid=np.isfinite(part['y']).any(1)
                    actual=np.array([np.median(row[np.isfinite(row)]) for row in part['y'][valid]])
                    np.testing.assert_allclose(np.mean(abs(actual[:,None]-part['pred'][valid]),axis=0),
                        [panel['score'][s]['mae'] for s in names],rtol=0,atol=2e-14)
                slices[label]=panel
                if cohort=='primary' and kind=='native':primary[g]=part
    adjusted={}
    if all(slices['primary/'+g+'/native'].get('gain',-1)>0 for g in natives):
        for g,panel in primary.items():
            adjusted[g]=json.loads(remote(adapter,implementation,'adjusted',stream_packet(**panel,draws=1000000)))['uncertainty']
    out=root/'results.json'
    save_json(out,dict(sites=list(natives),physical_cultures={g:v[2] for g,v in natives.items()},panels=slices,adjusted=adjusted,
        family_threshold=.05/(115*116),sources=sources,issue=proof['release']))
    save_json(repo/'results/repeat_turnover_16h_atlas115_summary.json',dict(primary={g:slices['primary/'+g+'/native'] for g in natives},
        adjusted=adjusted,comparisons=list(slices),all_results=digest(out)))


if __name__=='__main__':score(*(Path(p).resolve() for p in sys.argv[1:4]))
