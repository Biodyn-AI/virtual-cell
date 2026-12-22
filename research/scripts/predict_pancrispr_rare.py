"""Predict uncommon CRISPR dependencies from a measured landmark panel and fitted library controls."""
import argparse
import json
from pathlib import Path
import numpy as np


def aligned_query(genes,effects,pilot,median,minimum=.9):
    observed=np.asarray(effects,float)
    if observed.ndim!=2 or observed.shape[1]!=len(genes) or len(set(genes))!=len(genes):
        raise ValueError('Pilot input needs one unique gene per column')
    columns={name:i for i,name in enumerate(genes)}
    full=np.full((len(observed),len(pilot)),np.nan)
    for j,g in enumerate(pilot):
        if g in columns:
            full[:,j]=observed[:,columns[g]]
    if (np.isfinite(full).mean(1)<minimum).any() or np.isinf(full).any():
        raise ValueError('Insufficient finite pilot measurements')
    return np.where(np.isfinite(full),full,median)


def logodds(p):
    safe=np.clip(p,1e-4,1-1e-4)
    return np.log(safe)-np.log1p(-safe)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-35,35)))


def probability_below(sorted_rows,counts,cutoffs):
    """Jeffreys-smoothed empirical CDF along each gene's finite historical values."""
    ngene=sorted_rows.shape[0]
    if cutoffs.shape[1]!=ngene:
        raise ValueError('Threshold and fitted target axes differ')
    idx=np.arange(ngene)[None,:]
    lo=np.zeros(cutoffs.shape,dtype=int)
    hi=np.broadcast_to(counts,cutoffs.shape).astype(int).copy()
    while np.any(lo<hi):
        mid=(lo+hi)//2
        below=sorted_rows[idx,np.minimum(mid,sorted_rows.shape[1]-1)]<cutoffs
        active=lo<hi
        lo=np.where(active&below,mid+1,lo)
        hi=np.where(active&~below,mid,hi)
    return (lo+.5)/(counts+1)


def source_predictions(model,query):
    centered=np.clip((query-model['xmean'])/model['xsd'],-6,6)-model['zmean']
    mean=model['mean']+centered@model['continuous']
    events=model['frequency']+centered@model['event']
    deviation=(model['mean']-mean)/model['sd']
    lift=(events-model['frequency'])/np.maximum(np.sqrt(model['frequency']*(1-model['frequency'])),.05)
    b=model['logistic']
    source_logit=b[0]+b[1]*logodds(model['frequency'])+b[2]*deviation+b[3]*lift
    centered_logit=b[2]*deviation+b[3]*lift
    return mean,events,sigmoid(source_logit),centered_logit


def local_probability(model,lab,query,conditional):
    centered=np.clip((query-lab['xmean'])/model['xsd'],-6,6)
    kernel=(centered@lab['local_z'].T)/query.shape[1]
    return np.clip(conditional+kernel@lab['correction'],1e-5,1-1e-5)


def forecasts(model,lab,query):
    adjusted=query-lab['input_shift']
    mean,event,simple_logistic,logit_deviation=source_predictions(model,adjusted)
    cutoff=-.5-(mean+lab['shift'])
    historical=probability_below(model['residuals'],model['n'],cutoff)
    lab_resid=probability_below(lab['residuals'],lab['n'],cutoff)
    residual=(lab['n']*lab_resid+18*historical)/(lab['n']+18)
    base=np.broadcast_to(lab['prior'],mean.shape)
    conditional=sigmoid(logodds(base)+logit_deviation)
    binary=np.clip(base+event-model['frequency'],1e-5,1-1e-5)
    local=local_probability(model,lab,query,conditional)
    zscore=cutoff/lab['sd']
    return {'residual_cdf_eb':residual,'conditional_logistic':conditional,'binary_ridge':binary,
            'local_kernel':local,'equal_risk':(residual+conditional+binary+local)/4,'empirical_bayes':base,
            'continuous_z':sigmoid(1.7*zscore),'source_empirical_cdf':historical,'source_logistic':simple_logistic,
            'continuous_ridge':-(mean+lab['shift']),'historic_frequency':np.broadcast_to(model['frequency'],mean.shape)}


def predict(directory,query,output,library):
    metadata=json.loads((directory/'model.json').read_text())
    if library not in metadata['libraries']:
        raise ValueError('A matched calibration library is required')
    with np.load(directory/'historical.npz') as packed,np.load(directory/('library_'+library+'.npz')) as calibration,np.load(query) as q:
        source={key:packed[key] for key in packed.files}
        lab={key:calibration[key] for key in calibration.files}
        x=aligned_query(q['genes'].astype(str),q['effects'],source['pilot'].astype(str),source['xmedian']+lab['input_shift']).astype(source['xmean'].dtype)
        ids=q['ids'].astype(str)
        if len(set(ids))!=len(x) or len(ids)!=len(x):
            raise ValueError('Each donor needs a unique identifier')
        if metadata['selected']=='local_kernel':
            _,_,_,lift=source_predictions(source,x-lab['input_shift'])
            scores=local_probability(source,lab,x,sigmoid(logodds(lab['prior'])+lift))
        else:
            scores=forecasts(source,lab,x)[metadata['selected']]
        genes=source['genes']
        eligible=source['prevalence']<=.1
        top=genes[eligible][np.argsort(-scores[:,eligible],axis=1,kind='stable')[:,:100]]
        np.savez_compressed(output,genes=genes,ids=ids,scores=scores,prevalence=source['prevalence'],top100=top)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('query',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',required=True)
    args=parser.parse_args()
    predict(args.model,args.query,args.output,args.library)
