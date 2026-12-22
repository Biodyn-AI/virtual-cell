"""Predict unmeasured gene effects from a new human cell line's L200 fitness measurements."""
import argparse
from pathlib import Path
import numpy as np


def align_query(incoming,required,fill):
    genes=np.asarray(incoming['pilot']).astype(str);values=np.asarray(incoming['fitness'],dtype='f4')
    if genes.ndim!=1 or len(set(genes))!=len(genes) or values.ndim!=2 or values.shape[1]!=len(genes) or not len(values):
        raise ValueError('Provide a nonempty sample-by-landmark fitness matrix and unique Entrez identifiers')
    if np.isinf(values).any():raise ValueError('Infinite landmark effect')
    ids=np.asarray(incoming.get('ids',np.arange(len(values)).astype(str))).astype(str)
    if ids.shape!=(len(values),) or len(set(ids))!=len(ids) or np.any(ids==''):raise ValueError('Missing or duplicated sample IDs')
    supplied={k:i for i,k in enumerate(genes)};col=np.array([supplied.get(g,-1) for g in required]);present=col>=0
    x=np.broadcast_to(fill,(len(values),len(required))).copy().astype('f4');measured=np.zeros(x.shape,dtype=bool)
    block=values[:,col[present]]; observed=np.isfinite(block)
    measured[:,present]=observed;x[:,present]=np.where(observed,block,fill[present])
    if (measured.mean(1)<.9).any():raise ValueError('Each row needs at least 90% of the historical 192 landmarks')
    return ids,x,measured


def severity(x, reference, gene_reference):
    xc=reference-reference.mean();scale=(x-x.mean(1,keepdims=True))@xc/max(float(xc@xc),1e-10)
    return x.mean(1,keepdims=True)+np.clip(scale,0,2.5)[:,None]*(gene_reference-reference.mean())


def sparse_prediction(query,indices,weights):
    out=np.empty((len(query),len(indices)),dtype='f4')
    for i in range(0,len(indices),256):
        group=slice(i,i+256);out[:,group]=np.einsum('ngi,gi->ng',query[:,indices[group]],weights[group],optimize=True)
    return out


def predict(model, incoming, components=False):
    ids,x,observed=align_query(incoming,model['pilot'],model['fill'])
    med=model['median'];mean=model['mean'];rf=model['reference'];outputs={}
    for begin in range(0,len(x),32):
        raw=x[begin:begin+32];q=np.clip((raw-model['pilot_mean'])/model['pilot_sd'],-6,6);shape=(len(q),len(med))
        base=severity(raw,rf,med);bank={'median':np.broadcast_to(med,shape),'mean':np.broadcast_to(mean,shape),'severity':base}
        vectors=model['vec'];eigen=model['eig']
        for name,k,penalty in [('ridge_1',len(eigen),1.),('ridge_20',len(eigen),20.),('ridge_100',len(eigen),100.),('ridge_400',len(eigen),400.),('pc8',8,20.),('pc32',32,20.)]:
            bank[name]=mean+((q@vectors[:,:k])/(eigen[:k]+penalty))@model['proj_'+str(k)]
        residual=raw-severity(raw,rf,rf);sq=np.clip((residual-model['severity_mean'])/model['severity_sd'],-6,6)
        bank['severity_ridge']=(base+model['residual_y_mean']+sq@model['severity_beta']).astype('f4')
        train=model['standardized_history']; dist=np.maximum((q*q).sum(1)[:,None]+(train*train).sum(1)-2*q@train.T,0);ordered=np.argsort(dist,axis=1)
        for k in (3,15,50):bank['neighbor_'+str(k)]=np.stack([model['history_effects'][idx[:k]].mean(0) for idx in ordered])
        for key in ('top_1','top_5','top_10','published_features_ridge'):
            bank[key]=mean+sparse_prediction(q,model[key+'_indices'],model[key+'_beta'])
        raw_bank=np.array([bank[k] for k in model['components']],dtype='f4')
        bank['project']=np.einsum('gm,mig->ig',model['weights'][model['bins']],raw_bank).astype('f4')
        if components:
            bank['global']=np.einsum('m,mig->ig',model['global_weights'],raw_bank).astype('f4');bank['equal']=raw_bank.mean(0)
        for key in (bank if components else ('project',)):outputs.setdefault(key,[]).append(bank[key])
    scores={k:np.concatenate(v).astype('f4',copy=False) for k,v in outputs.items()}
    return ids,observed,scores


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parameters','query','destination'):parser.add_argument(name,type=Path)
    parser.add_argument('--components',action='store_true',help='Include all frozen baseline and component estimates')
    args=parser.parse_args()
    with np.load(args.parameters) as src,np.load(args.query) as inp:
        model={k:src[k] for k in src.files};ids,measured,pred=predict(model,inp,args.components)
        record=dict(ids=ids,genes=model['genes'],symbols=model['symbols'],fitness=pred['project'],pilot=model['pilot'],measured_pilot=measured)
        if args.components:record.update(names=list(pred),forecasts=np.array(list(pred.values())))
        np.savez_compressed(args.destination,**record)
