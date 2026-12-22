"""Identify similar cell lines through a drug's history with other partners."""
import numpy as np
import pandas as pd

from scripts.repeat_nci_analog import canonical, check, nci


ARMS = ('partner_none','partner_history','partner_kernel','partner_rotated','partner_aligned','partner')
MATCH = ['pair','dose0','dose1']


def center(values):
    mask = np.isfinite(values)
    observed = np.ma.array(values,mask=~mask)
    typical = np.ma.median(observed,axis=0).filled(0.)
    return np.clip(values-typical,-60.,60.)


def history_blocks(values):
    """Use one column per other partner and dose, preserving a separate missing flag."""
    n = len(values)
    if values.shape[1]==0:
        return np.zeros((n,5)),np.zeros((n,n))
    mask = np.isfinite(values[:,:,0])
    count = mask.sum(1)
    departures = center(values)
    observed = np.ma.array(departures,mask=~np.isfinite(departures))
    summaries = [np.ma.median(v,axis=1).filled(0.) for v in (observed,np.abs(observed))]
    scale = count/(count+5.)
    summary = np.column_stack((np.hstack(summaries)*scale[:,None],count))
    x = observed.filled(0.)
    rms = np.sqrt((x*x).sum(0)/mask.sum(0).clip(1)[:,None])
    x = (x/np.maximum(rms,5.)).clip(-3.,3.)
    kernel = np.zeros((n,n))
    for measurements in x.transpose(2,0,1):
        normalized = measurements/np.sqrt(4.+(measurements**2).sum(1,keepdims=True))
        kernel += .5*(normalized@normalized.T)
    return summary,kernel


def profiles(history, lines):
    h = canonical(history)
    h['growth'] = history.response.to_numpy()
    h['residual'] = h.growth-nci(history.a1.to_numpy(),history.b1.to_numpy())
    grouped = h.groupby(MATCH+['line'])[['growth','residual']].median()
    keys = list(grouped.groupby(level=[0,1,2],sort=False).indices)
    numbers = {key:i for i,key in enumerate(keys)}
    # The same matrix provides both profiles and the direct support peers.
    matrix = np.full((len(lines),len(keys),2),np.nan)
    matrix[grouped.index.get_level_values(3).map(lines),
           grouped.index.droplevel(3).map(numbers)] = grouped.to_numpy()
    lookup = {}
    for j,(pair,da,db) in enumerate(keys):
        a,b = pair.split('/')
        if a!=b:
            lookup.setdefault((a,da),[]).append((j,b))
            lookup.setdefault((b,db),[]).append((j,a))
    return matrix,numbers,lookup


def features(history, query):
    check(history,query)
    lines = {k:i for i,k in enumerate(sorted(history.line.unique()))}
    matrix,numbers,lookup = profiles(history,lines)
    q = canonical(query)
    line = query.line.map(lines).to_numpy()
    readings = query[['a1','b1']].to_numpy()
    reverse = query['first'].to_numpy()>query.second.to_numpy()
    high = np.where(reverse[:,None],readings[:,::-1],readings)
    output = np.empty((len(q),3,13))
    for key,ids in q.groupby(MATCH,sort=False).indices.items():
        a,b = key[0].split('/')
        parts = []
        for agent,dose,other in ((a,key[1],b),(b,key[2],a)):
            columns = [j for j,partner in lookup.get((agent,dose),()) if partner!=other]
            parts.append(history_blocks(matrix[:,columns]))
        gram = (parts[0][1]+parts[1][1])/2
        pred = np.zeros((len(lines),2))
        control = np.zeros_like(pred)
        if key in numbers:
            y = matrix[:,numbers[key]]
            peers = np.flatnonzero(np.isfinite(y[:,0]))
            dual = np.linalg.solve(gram[np.ix_(peers,peers)]+np.eye(len(peers)),center(y[peers]))
            pred = gram[:,peers]@dual
            # Rotate both sides of the fit while keeping the observed labels fixed.
            # The held line therefore stays disjoint from all contributing peers.
            shifted = (peers+1)%len(lines)
            rotated = np.linalg.solve(gram[np.ix_(shifted,shifted)]+np.eye(len(peers)),center(y[peers]))
            control = gram[:,shifted]@rotated
        weight = .5+.5*np.sign(high[ids,:1]-high[ids,1:])
        for j,estimates in enumerate((pred,pred,control)):
            rows = (line[ids]+int(j>0))%len(lines)
            first,second = (v[0][rows] for v in parts)
            output[ids,j] = np.column_stack((weight*first+(1-weight)*second,
                                             (1-weight)*first+weight*second,
                                             estimates[rows],gram.diagonal()[rows]))
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite partner profile')
    return output


def select(values, arm):
    if arm not in ARMS or values.shape!=(len(values),3,13):
        raise ValueError('Expected the aligned and rotated profiles')
    x = values[:,{'partner_rotated':1,'partner_aligned':2}.get(arm,0)].copy()
    if arm in ('partner_none','partner_history'):
        x[:,10:] = 0.
    if arm in ('partner_none','partner_kernel'):
        x[:,:10] = 0.
    return x
