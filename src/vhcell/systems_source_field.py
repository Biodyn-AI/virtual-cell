"""Exact group selection and paired chromosome intervals for source-transfer experiments."""
import numpy as np

from .systems_comparison import averages


def draws_for(width,draws,seed):
    sampled = np.random.default_rng(seed).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:width+1] = 1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],sampled),1.)
    return weights


def contenders(labels,spec,existing,controls,nominees):
    """Own mixtures are evaluated outside the eligible rival field."""
    a,b = np.asarray([s[:2] for s in spec]).T
    historical = (a<existing)&(b<existing)
    control = np.isin([*labels],list(controls))
    groups = {}
    for model in nominees:
        index = labels.index(model)
        eligible = (a!=index)&(b!=index)
        groups[model] = dict(field=np.flatnonzero(eligible),
            single=np.flatnonzero(eligible & (a==b)),
            historical=np.flatnonzero(eligible & historical),
            new=np.flatnonzero(eligible & ~historical),
            own_pairs=np.flatnonzero(~eligible & (a!=b)),
            controls=np.flatnonzero(eligible & control[a] & control[b]))
        if any(len(ids)==0 for ids in groups[model].values()):
            raise ValueError('Empty comparison group')
    return groups


def screen(values,counts,ids,winner):
    """Every resampled study mean lies above its minimum chromosome margin."""
    bound = np.zeros(len(ids))
    for v,n in zip(values,counts,strict=True):
        observed = n>0
        observed_means = v[observed]/n[observed,None]
        margins = observed_means[:,ids]-observed_means[:,[winner]]
        bound += margins.min(0)
    # Strictly dominated choices cannot win. Keep ties and numerical near-ties.
    return ids[bound<=1.e-10]


def summary(model,key,winner,n,chosen,rival,draws):
    gain = rival-chosen
    pct = np.divide(100*gain,rival,out=np.full_like(gain,np.nan),where=rival>0)
    row = dict(model=model,comparison=key,rivals=n,winner=winner,loss=float(chosen[0]),
               rival_loss=float(rival[0]),gain=float(gain[0]),
               gain_pct=float(pct[0]) if rival[0]>0 else None,draws=draws,
               omissions=gain[1:-draws].tolist(),undefined=int((rival[-draws:]==0).sum()))
    for suffix,z in [('',gain),('_pct',pct)]:
        tails = np.quantile(z[-draws:],[.025,.975,.0125,.9875,.00625,.99375])
        for tag,pair in zip(('95','97_5','98_75'),tails.reshape(3,2),strict=True):
            for side,value in zip(('lower','upper'),pair,strict=True):
                row[side+suffix+'_'+tag] = float(value) if np.isfinite(value) else None
    return row


def compare(values,counts,names,k,groups,draws,seed,chunk=128):
    """Share a single set of paired draws across nominees and all competitor groups."""
    if (values.shape!=(*counts.shape,len(names)) or len(set(names))!=len(names)
            or not np.isfinite(values).all() or (values<0).any() or (counts<0).any()
            or np.any(values[counts==0]!=0)):
        raise ValueError('Invalid chromosome loss table')
    w = draws_for(counts.shape[1],draws,seed)
    point = averages(values,counts,w[:1])[0]
    roster = {}
    active = np.zeros(len(names),bool)
    active[:k] = True
    for model,contests in groups.items():
        for key,ids in contests.items():
            winner = ids[np.argmin(point[ids])]
            relevant = screen(values,counts,ids,winner)
            active[relevant] = True
            mask = np.zeros(len(names),bool)
            mask[relevant] = True
            roster[model,key] = (winner,mask,np.full(len(w),np.inf))
    fixed = {int(winner) for winner,_,_ in roster.values()}|set(range(k))
    observed = {}
    candidates = np.flatnonzero(active)
    for begin in range(0,len(candidates),chunk):
        block = candidates[begin:begin+chunk]
        table = np.asfortranarray(averages(values[:,:,block],counts,w))
        for i,j in enumerate(block):
            if j in fixed:
                observed[j] = table[:,i].copy()
        for _,mask,best in roster.values():
            ix = mask[block]
            if ix.any():
                minimum = table.min(1) if ix.all() else table[:,ix].min(1)
                np.minimum(best,minimum,out=best)
    reports = {}
    for model,contests in groups.items():
        idx = names.index(model)
        if idx>=k:
            raise ValueError('Nominee must be an individual model')
        chosen = observed[idx]
        rows = [summary(model,names[j],names[j],1,chosen,observed[j],draws)
                for j in sorted(fixed) if j!=idx]
        for key,ids in contests.items():
            winner,mask,best = roster[model,key]
            if abs(point[winner]-best[0])>1.e-12 or not np.isfinite(best).all():
                raise ValueError('Reselection failed')
            row = summary(model,key,names[winner],len(ids),chosen,best,draws)
            row['retained'] = int(mask.sum())
            rows.append(row)
        reports[model] = rows
    return reports
