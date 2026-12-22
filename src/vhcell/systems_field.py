"""Evaluate the full pairwise prediction field without materializing a gene by rival cube."""
from itertools import combinations

import numpy as np

from .systems_comparison import averages


def build_field(labels):
    names = list(labels)
    spec = [(i,i,1.) for i in range(len(names))]
    for i,j in combinations(range(len(labels)),2):
        for weight in (.25,.5,.75):
            names.append(f'{int(100*weight)}%:{labels[i]}+{labels[j]}')
            spec.append((i,j,weight))
    if len(labels)<2 or len(set(names))!=len(names) or {'field','own_pairs'} & set(names):
        raise ValueError('Ambiguous competitor names')
    return names,spec


def losses(y,p,c,roster,spec,chunk=32):
    """Apply the absolute value after mixing, then aggregate by chromosome."""
    valid = np.isfinite(y)
    if (p.ndim!=3 or p.shape[1:]!=y.shape or len(c)!=len(y) or not np.isfinite(p).all()
            or not set(c[valid.any(1)])<=set(roster) or len(set(roster))!=len(roster)):
        raise ValueError('Invalid input panel')
    group = np.repeat(c,valid.sum(1))
    order = np.argsort(group,kind='stable')
    labels,first,counts = np.unique(group[order],return_index=True,return_counts=True)
    loc = [roster.index(key) for key in labels]
    predictions,truth = p[:,valid][:,order], y[valid][order]
    totals = np.zeros((len(roster),len(spec)))
    sizes = np.zeros(len(roster),int)
    sizes[loc] = counts
    for start in range(0,len(spec),chunk):
        parts = spec[start:start+chunk]
        block = np.stack([w*predictions[i]+(1-w)*predictions[j] for i,j,w in parts])
        block -= truth
        np.abs(block,out=block)
        totals[loc,start:start+chunk] = np.add.reduceat(block,first,axis=1).T
    return totals,sizes


def _summaries(labels,chosen,rivals,winners,counts,width,draws,nominee):
    gain = rivals-chosen[:,None]
    pct = np.divide(100*gain,rivals,out=np.full_like(gain,np.nan),where=rivals>0)
    intervals = {}
    for suffix,vector in (('',gain),('_pct',pct)):
        q = np.quantile(vector[-draws:],[.0125,.025,.975,.9875],axis=0)
        for tag,v in zip(('lower@_97_5','lower@_95','upper@_95','upper@_97_5'),q):
            intervals[tag.replace('@',suffix)] = v
    for j,key in enumerate(labels):
        row = dict(model=nominee,comparison=key,rivals=counts[j],winner=winners[j],
                   loss=float(chosen[0]),rival_loss=float(rivals[0,j]),gain=float(gain[0,j]),
                   gain_pct=float(pct[0,j]) if rivals[0,j]>0 else None,draws=draws,
                   omissions=gain[1:width+1,j].tolist(),
                   undefined=int((rivals[-draws:,j]==0).sum()))
        for name,value in intervals.items():
            row[name] = float(value[j]) if np.isfinite(value[j]) else None
        yield row


def evaluate(totals,counts,names,spec,nominees,draws,seed,chunk=96):
    """Compute each comparison plus two independently reselected minima per nominee."""
    width = counts.shape[1]
    if (totals.shape!=(*counts.shape,len(names)) or len(spec)!=len(names) or width<2
            or not np.isfinite(totals).all() or draws<1):
        raise ValueError('Incomplete losses')
    choice = np.random.default_rng(seed).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:1+width] = 1-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1)
    output = []
    for nominee in nominees:
        index = names.index(nominee)
        if spec[index][:2]!=(index,index):
            raise ValueError('Nominee must be an individual model')
        chosen = averages(totals[:,:,[index]],counts,weights)[:,0]
        best = np.full((len(chosen),2),np.inf)
        winners = [None,None]
        sizes = [0,0]
        ids = [j for j in range(len(names)) if j!=index]
        for start in range(0,len(ids),chunk):
            block = ids[start:start+chunk]
            values = averages(totals[:,:,block],counts,weights)
            labels = [names[j] for j in block]
            output.extend(_summaries(labels,chosen,values,labels,[1]*len(labels),width,draws,nominee))
            for j,k in enumerate(block):
                group = int(index in spec[k][:2])
                sizes[group] += 1
                if values[0,j]<best[0,group]:
                    winners[group] = names[k]
                np.minimum(best[:,group],values[:,j],out=best[:,group])
        output.extend(_summaries(['field','own_pairs'],chosen,best,winners,sizes,width,draws,nominee))
    return output
