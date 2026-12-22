"""Fit masked Project Score comparisons with historical donor folds and identical held inputs."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from pancrispr_landmark import component_forecasts,convex_weights,group_folds
from pancrispr_landmark_score import calibrations,output_fit
from organoid_trplet_score import axis_map


def historical_weights(oof,truth,max_iterations=160):
    rows,cols=np.where(np.isfinite(truth))
    if len(rows)>200000:
        take=np.random.default_rng(20261205).choice(len(rows),200000,replace=False);rows=rows[take];cols=cols[take]
    observed=truth[rows,cols];matrix=oof[:,rows,cols].T
    global_weights=convex_weights(matrix,observed,max_iterations)
    spread=np.nanstd(truth,axis=0);bins=np.searchsorted(np.quantile(spread,[.25,.5,.75]),spread);weights=[]
    for group in range(4):
        selected=bins[cols]==group
        local=convex_weights(matrix[selected],observed[selected],max_iterations) if selected.any() else global_weights
        weights.append(.75*local+.25*global_weights)
    return global_weights,np.asarray(weights),bins


def blend(oof,truth,future):
    global_weights,weights,bins=historical_weights(oof,truth)
    return dict(pooled=np.einsum('m,mig->ig',global_weights,future),quartiles=np.einsum('gm,mig->ig',weights[bins],future))


def shrink_forecasts(oof,fit_train,query,y,folds):
    full=calibrations(query,output_fit(fit_train,y));held={k:np.empty_like(oof) for k in full}
    for fold in np.unique(folds):
        use=folds!=fold
        # The held-fold labels never inform their own calibration; the native predictions use no local labels.
        variants=calibrations(oof[~use],output_fit(oof[use],y[use]))
        for name,value in variants.items():held[name][~use]=value
    return held,full


def local_components(x,y,query,features,folds):
    oof={}
    for fold in np.unique(folds):
        held=folds==fold;bank=component_forecasts(x[~held],y[~held],x[held],features)
        for k,p in bank.items():
            if k not in oof:oof[k]=np.empty(y.shape,dtype='f4')
            oof[k][held]=p
    return oof,component_forecasts(x,y,query,features)


def add_forests(local_oof,query,bank,ro,rq,y,folds):
    n=len(y);oof,testing=shrink_forecasts(bank[:n],bank[n:2*n],bank[2*n:],y,folds)
    for k in testing:local_oof['goloco_'+k]=oof[k];query['goloco_'+k]=testing[k]
    local_oof['local_refit']=ro;query['local_refit']=rq
    # Per-target calibrations both use only observations from the historical patients.
    refit_oof,calibrated=shrink_forecasts(ro,ro,rq,y,folds)
    for k in ('offset','affine40'):
        local_oof['local_refit_'+k]=refit_oof[k];query['local_refit_'+k]=calibrated[k]


def train(study,stage):
    dest=study/f'forecast_{stage}.npz'
    if dest.exists() or (study/'forecast_seal.json').exists():raise ValueError('This numerical forecast is already frozen')
    with np.load(study/'inputs.npz') as b,np.load(study/'forest_axis.npz') as f:
        ids=b['ids'];pilots=f['pilot'];cols=axis_map(b['pilot'],pilots);x=b['train_x'][:,cols];q=b['query'][:,cols];folds=group_folds(b['development_tissue'])
        local_genes=b['genes'];all_y=b['train_y'];native_genes=f['genes'];native_features=f['features']
        safe=f['safe_targets']
    if stage=='wide':
        genes=safe;features=np.zeros((len(genes),1),dtype=int)
    else:
        with np.load(study/'native_bank.npz') as b:
            genes=b['genes'];features=native_features[axis_map(native_genes,genes)];bank=b['pred'];primary=b['primary']
        if stage=='primary':
            ix=axis_map(genes,primary);genes=genes[ix];features=features[ix];bank=bank[:,ix]
    y=all_y[:,axis_map(local_genes,genes)]
    local_oof,query=local_components(x,y,q,features,folds)
    if stage=='wide':
        # Complete 190-input native feature lists exist on the matched panel only.
        local_oof.pop('published_features_ridge');query.pop('published_features_ridge')
    names=[k for k in query if k!='published_features_ridge']
    model=blend(np.stack([local_oof[k] for k in names]),y,np.stack([query[k] for k in names]))
    fixed=dict(query);fixed.update({'local_'+key:v for key,v in model.items()})
    fixed['local_equal']=np.stack([query[k] for k in names]).mean(0)
    if stage!='wide':
        with np.load(study/'refit.npz') as b:
            select=axis_map(b['genes'],genes);ro=b['oof'][:,select];rq=b['query'][:,select]
        add_forests(local_oof,query,bank,ro,rq,y,folds)
        fixed.update(query)
        symmetric=blend(np.stack(list(local_oof.values())),y,np.stack(list(query.values())))
        fixed.update({'joint_'+k:v for k,v in symmetric.items()})
    np.savez_compressed(dest,genes=genes,ids=ids,methods=list(fixed),values=np.stack(list(fixed.values())).astype('f4'))
    print('Frozen',stage,len(genes),'targets and',len(fixed),'forecasts',flush=True)


def refit(study,workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with np.load(study/'inputs.npz') as b,np.load(study/'forest_axis.npz') as a,np.load(study/'native_bank.npz') as f:
        genes=f['genes'];i=axis_map(a['genes'],genes);cols=axis_map(b['pilot'],a['pilot'])
        arguments=(b['train_x'][:,cols],b['query'][:,cols],b['train_y'][:,axis_map(b['genes'],genes)],a['features'][i],a['entrez'][i],f['trees'],a['fold'])
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),initializer=initialize,initargs=arguments) as pool:
        output=list(pool.map(fit_gene,range(len(genes)),chunksize=2))
    oof=np.stack([m[0] for m in output]).T;query=np.stack([m[1] for m in output]).T
    np.savez_compressed(study/'refit.npz',genes=genes,oof=oof,query=query)
    print('Refitted',len(genes),'independent target forests in all historical folds',flush=True)


def initialize(*arrays):
    global REFIT_SOURCE
    REFIT_SOURCE=arrays


def fit_gene(i):
    from pancrispr_independent_refit import fit_one,PARAMS
    x,q,y,features,entrez,trees,folds=REFIT_SOURCE;params=dict(PARAMS,n_estimators=int(trees[i]));out=np.empty(len(x))
    for k in np.unique(folds):
        train=folds!=k;out[~train]=fit_one(x[train],y[train,i],x[~train],features[i],entrez[i],params)
    return out,fit_one(x,y[:,i],q,features[i],entrez[i],params)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['wide','native','primary','refit']);p.add_argument('study',type=Path);p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='refit':refit(args.study,args.workers)
        else:train(args.study,args.stage)
