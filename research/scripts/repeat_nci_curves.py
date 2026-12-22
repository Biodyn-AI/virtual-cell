"""Conditional peer transfer and same-date departures from expected growth."""
import numpy as np
import pandas as pd
from scripts import repeat_nci_analog as a

ARMS=('base_ensemble','curve_only','day_only','curve_rotated','curve_nokernel',
      'curve_uniform','curve_tree','curve_day')
MATCH=['pair','dose0','dose1']
SIX=a.MONO
MEASURES=['growth','residual','minimum_gap']


def core(x,y,z):
    """Weighted medians, departures from a common median, mass and effective support."""
    delta=(z[:,None,:]-x[None,:,:])/15.
    d2=(delta**2)@np.array([.5,1.,.5,.5,1.,.5])
    weights=(1.+d2/2.)**-2
    middle=np.median(y,axis=0)
    out=np.empty((len(z),3,8))
    # Shift labels together, preserving their marginal distribution and fixed weights.
    for j,(labels,w) in enumerate(((y,weights),(np.roll(y,1,axis=0),weights),(y,np.ones_like(weights)))):
        mass=w.sum(1)
        for k,values in enumerate(labels.T):
            order=np.argsort(values)
            index=(np.cumsum(w[:,order],axis=1)<.5*mass[:,None]).sum(1)
            out[:,j,k]=values[order[index]]
        out[:,j,3:6]=out[:,j,:3]-middle
        out[:,j,6]=mass
        out[:,j,7]=mass**2/(w**2).sum(1)
    return out


def align(frame):
    ordered=a.canonical(frame)
    reverse=(frame['first']>frame.second).to_numpy()
    mono=frame[SIX].to_numpy().reshape(-1,2,3)
    ordered[SIX]=np.where(reverse[:,None,None],mono[:,::-1],mono).reshape(-1,6)
    return ordered


def curves(h,q):
    # A query with no matching dose has no transferred value or correction.
    out=np.zeros((len(q),3,8))
    groups=h.groupby(MATCH,sort=False).indices
    for key,ix in q.groupby(MATCH+['lot0','lot1'],sort=False).indices.items():
        donors=groups.get(key[:3])
        if donors is None:
            continue
        choices=h.iloc[donors]
        same=(choices.lot0==key[3])&(choices.lot1==key[4])
        if same.any():
            choices=choices.loc[same]
        peers=choices.groupby('line',sort=True)[SIX+MEASURES].median()
        out[ix]=core(peers[SIX].to_numpy(),peers[MEASURES].to_numpy(),q.iloc[ix][SIX].to_numpy())
    return out


def roles(middle,values):
    high=(middle==middle.max(1,keepdims=True)).astype(float)
    high/=high.sum(1,keepdims=True)
    return np.column_stack(((values*high[:,:,None]).sum(1),(values*(1-high[:,:,None])).sum(1)))


def day(history,h,query):
    """Summarize same-line, same-day support, after removing each pair's usual residual."""
    key=['line','date']
    h=h.copy()
    h['date']=history.date.to_numpy()
    usual=h.groupby(MATCH+['line']).residual.median().groupby(level=[0,1,2]).median()
    h['adjusted']=h.residual.to_numpy()-usual.reindex(pd.MultiIndex.from_frame(h[MATCH])).to_numpy()
    h['weak']=h.residual.where(h[['a1','b1']].min(axis=1)>=80.)
    h['dispersion']=abs(h.adjusted)
    columns=['residual','adjusted','minimum_gap','dispersion']

    def lookup(pool,keys,receiving,terms):
        records=pool.groupby(keys,sort=False)
        index=pd.MultiIndex.from_frame(receiving[keys])
        n=records.size().reindex(index).fillna(0.).to_numpy()
        med=records[terms].median().reindex(index).fillna(0.).to_numpy()
        return np.column_stack((med*(n/(n+5.))[:,None],n))

    by_day=h.groupby(key+MATCH,as_index=False,sort=False)[columns+['weak']].median()
    common=lookup(by_day,key,query,columns)
    near=lookup(by_day.dropna(subset=['weak']),key,query,['weak'])

    def stacked(frame):
        return pd.concat([frame[key+[agent,'dose_'+side,'lot_'+side]].set_axis(
            key+['agent','dose','lot'],axis=1) for side,agent in [('a','first'),('b','second')]],
            ignore_index=True)

    drugs=stacked(history)
    drugs['pair']=np.tile(h.pair,2)
    terms=columns[:2]
    drugs[terms]=np.tile(h[terms].to_numpy(),(2,1))
    by_agent=key+['agent','dose','lot']
    pool=drugs.groupby(by_agent+['pair'],sort=False,as_index=False)[terms].median()
    estimates=lookup(pool,by_agent,stacked(query),terms)
    sorted_estimates=roles(query[['a1','b1']].to_numpy(),estimates.reshape(2,len(query),-1).transpose(1,0,2))
    return np.column_stack((common,near,sorted_estimates))


def exposures(history,query):
    a.check(history,query)
    h,q=align(history),align(query)
    h['growth']=history.response.to_numpy()
    h['residual']=h.growth-a.nci(h.a1,h.b1)
    h['minimum_gap']=h.growth-np.minimum(h.a1,h.b1)
    return dict(curve=curves(h,q),date=day(history,h,query))


def design(mono,bank,analog,features,arm,direct):
    if arm not in ARMS:
        raise ValueError('Unknown model')
    if arm=='curve_nokernel':
        analog=dict(analog,kernel=np.zeros_like(analog['kernel']))
    start,base=a.design(mono,bank,analog,'analog_direct' if direct else 'analog_tree')
    blocks=[base]
    mid=mono[:,:,1]
    if arm not in ('base_ensemble','day_only'):
        mode={'curve_rotated':1,'curve_uniform':2}.get(arm,0)
        added=features['curve'][:,mode,:].copy()
        added[:,:3]+=np.column_stack((-start,bank['nci']-start,mid.min(1)-start))
        added[added[:,6]==0.]=0.
        blocks.extend((roles(mid,mono),added))
    if arm not in ('base_ensemble','curve_only'):
        blocks.append(features['date'])
    x=np.column_stack(blocks)
    if not np.isfinite(x).all():
        raise ValueError('Missing design')
    return start,x


def reject_copy(p):
    # Screen on a small prefix, then check every suspect over the whole laboratory.
    r=p.shape[1]-1
    i,j=np.triu_indices(r)
    mask=np.ones(len(i),bool)
    for row in p[:8]:
        mask &= np.abs((row[i]+row[j])/2-row[-1])<1.e-10
    for s,t in zip(i[mask],j[mask],strict=True):
        if np.max(abs(.5*(p[:,s]+p[:,t])-p[:,-1]))<1.e-10:
            raise ValueError('A rival reproduces the nominee')
