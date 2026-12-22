"""Protect all 77 equal-input forecasts and compare held ranks using tied-cell paired resampling."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from repeat_p21_cross_sectional_source import SCHEMAS,extract
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

NOMINEE='blend_intact'
PAIRS={'native_clearance':('native_intact','native_clearance_disabled'),'native_p53':('native_intact','native_p53_disabled'),'nominee_clearance':(NOMINEE,'blend_clearance_disabled'),'nominee_p53':(NOMINEE,'blend_p53_disabled'),'phenotype':(NOMINEE,'phenotype_ridge4'),'direct_rank_regression':(NOMINEE,'direct_linear')}


def verify_kumo(quantiles,median,average):
    # The published DataFrame conversion returns a quantile-column-major float32 matrix.
    # Archiving concatenated row batches preserves every value but changes its NumPy strides.
    # Reconstruct the native reduction order and require bit-exact equality for both outputs.
    original=np.asfortranarray(quantiles)
    np.testing.assert_array_equal(median,original[:,499])
    np.testing.assert_array_equal(average,original.mean(axis=1))


def freeze(f):
    manifest={};roster=None
    for s in SCHEMAS:
        p=f/(s+'_packet.npz');sd=digest(p);pack=json.loads(p.with_suffix('.json').read_text())
        if pack['packet']!=sd or pack['query_p21_read']:raise ValueError(s)
        with np.load(p) as payload:ids=payload['ids'];train=payload['train_ids']
        names=[];values=[]
        for kind in ('model','kumo_medium','tabicl'):
            public=kind!='model';path=(f/'public' if public else f)/(s+'_'+kind+'.npz');side=path.with_suffix('.json');cert=json.loads(side.read_text())
            if cert['output' if public else 'sha256']!=digest(path) or cert['packet']!=sd:raise ValueError((s,kind))
            with np.load(path) as b:
                np.testing.assert_array_equal(ids,b['ids']);v=b['values'];labels=b['names'].tolist()
                if public:np.testing.assert_array_equal(train,b['train_ids'])
                if kind=='kumo_medium':
                    q=b['quantiles']
                    if q.shape!=(len(ids),999):raise ValueError('Missing actual Kumo quantiles')
                    verify_kumo(q,v[:,labels.index('kumo_medium/median')],v[:,labels.index('kumo_medium/quantile_average')])
                if not np.isfinite(v).all() or v.shape!=(len(ids),len(labels)):raise ValueError(kind)
                names.extend(labels);values.append(v)
            for fp in (path,side):manifest[str(fp.relative_to(f))]=digest(fp)
        if len(set(names))!=77 or (roster and names!=roster):raise ValueError('Different designated fields')
        roster=names;dest=f/(s+'_frozen.npz');save_npz(dest,dict(ids=ids,names=np.array(names),values=np.column_stack(values)))
        for fp in (dest,p,p.with_suffix('.json'),f/(s+'_roster.npz'),f/(s+'_roster.json')):manifest[fp.name]=digest(fp)
    for n in ('native.npz','registration.md'):manifest[n]=digest(f/n)
    save_json(f/'issue_manifest.json',dict(files=manifest,nominee=NOMINEE,pairs=PAIRS,roster=roster))


def setup_ranks(v):
    index=np.argsort(v,kind='stable');starts=np.r_[0,np.flatnonzero(np.diff(v[index])!=0)+1];end=np.r_[starts[1:],len(v)];return index,starts,np.repeat(np.arange(len(starts)),end-starts)


def weighted_midrank(w,info):
    ix,starts,mapping=info
    grouped=np.add.reduceat(w[:,ix],starts,axis=1);mid=np.cumsum(grouped,axis=1)-.5*grouped
    return mid[:,mapping]-w.sum(axis=1)[:,None]/2


def bootstrap_correlations(w,y_info,methods):
    n=len(w);ys=np.empty(w.shape,float);ys[:,y_info[0]]=weighted_midrank(w,y_info);yw=ys*w;y2=(yw*ys).sum(axis=1);mat=np.zeros((n,len(methods)))
    for j,info in enumerate(methods):
        ix=info[0];r=weighted_midrank(w,info);s=np.sqrt(y2*(w[:,ix]*r*r).sum(axis=1));mat[:,j]=np.divide((r*yw[:,ix]).sum(axis=1),s,out=np.zeros(n),where=s>0)
    return mat


def inspect_site(f,s,reps=4096,tail=False,endpoint=None):
    endpoint=f/(s+'_outcomes.npz') if endpoint is None else endpoint
    with np.load(f/(s+'_frozen.npz')) as b,np.load(endpoint) as o:
        np.testing.assert_array_equal(b['ids'],o['ids']);sel=o['observed'];y=o['target'][sel];v=b['values'][sel];names=b['names'].tolist()
    n=len(y);idx=names.index(NOMINEE);alt=np.arange(len(names))!=idx;ys=setup_ranks(y);xs=[setup_ranks(col) for col in v.T];corr=bootstrap_correlations(np.ones((1,n),dtype=int),ys,xs)[0];rivals=np.flatnonzero(alt);best=rivals[corr[alt].argmax()];rng=np.random.default_rng(87011);draws=[];peak=[]
    if len(ys[1])<2:raise ValueError('The measured target is constant')
    for start in range(0,reps,32):
        w=rng.multinomial(n,np.full(n,1/n),size=min(32,reps-start));stats=bootstrap_correlations(w,ys,xs)
        if tail:peak.extend(stats[:,idx]-stats[:,alt].max(axis=1))
        else:draws.append(stats)
    if tail:
        g=np.asarray(peak);return dict(draws=len(g),probability_nonpositive=float((1+np.sum(g<=0))/(1+len(g))),adjusted_one_sided_lower=float(np.quantile(g,.05/(87*88))),threshold=.05/(87*88))
    boot=np.vstack(draws);ci=lambda z:np.percentile(z,[2.5,97.5],axis=0);limits=ci(boot);gains=ci(boot[:,idx,None]-boot);raw_percentile=(rankdata(y)-.5)/n;maes=np.abs(v-raw_percentile[:,None]).mean(axis=0);a,b=np.triu_indices(n,1);pairs=np.sign(y[a]-y[b]);methods={}
    for j,name in enumerate(names):
        methods[name]=dict(spearman=float(corr[j]),rank=int(1+np.sum(corr>corr[j]+1e-13)),cell_conditional_95=limits[:,j].tolist(),nominee_minus_method_95=gains[:,j].tolist(),percentile_mae=float(maes[j]),concordance=float(.5+.5*np.mean(pairs*np.sign(v[a,j]-v[b,j]))))
    contrasts={}
    for label,(on,off) in PAIRS.items():
        i,j=names.index(on),names.index(off);contrasts[label]=dict(intact=on,reference=off,gain=float(corr[i]-corr[j]),conditional_95=ci(boot[:,i]-boot[:,j]).tolist())
    return dict(issued=len(sel),observed=n,nominee=NOMINEE,rank=methods[NOMINEE]['rank'],spearman=float(corr[idx]),strongest=names[best],gain=float(corr[idx]-corr[best]),reselected_95=ci(boot[:,idx]-boot[:,alt].max(axis=1)).tolist(),methods=methods,paired=contrasts,between_preparation_95=None,output=digest(endpoint))


def score(f):
    manifest=f/'issue_manifest.json';restore=json.loads((f/'issue_restore.json').read_text())
    if digest(manifest)!=restore['issue_manifest']:raise ValueError('Incomplete protection')
    for n,d in json.loads(manifest.read_text())['files'].items():
        if digest(f/n)!=d:raise ValueError(n)
    rows={}
    for s in SCHEMAS:extract(f,s,'outcomes');rows[s]=inspect_site(f,s)
    if all(r['gain']>1e-13 for r in rows.values()):
        for s in SCHEMAS:rows[s]['familywise']=inspect_site(f,s,1048576,True)
    save_json(f/'held_results.json',dict(family=87,issue=digest(manifest),nominee=NOMINEE,groups=rows))


if __name__=='__main__':
    args=sys.argv[1:];(freeze if args[0]=='freeze' else score)(Path(args[1]))
