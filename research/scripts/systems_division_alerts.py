"""982. Which forecasts detect the most divisions for the same number of reviews?"""
import json
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scripts import systems_division_trust_score as prior
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-alerts'
PRIOR = 'e81e38c0e06ae1c709b7a3b01d8d706194faf4d58083707013d2950c4392f93c'
PLAN = '4a865d6ab74fc5aaefa86dab617c59cb6614ffe2163356c8ba042b62d110c7ec'


def previous(rel):
    return b.checked(prior.m.HOME/rel,b.manifest(prior.m.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_alerts_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    prior.m.freeze(b.digest(previous('frozen.sha256')))


def literal(idx,hour,y,bank):
    """Reference calculation for a small bank of forecasts including ties at the cutoff."""
    n = idx.max()+1
    alerts,chance = np.zeros(n,int),np.zeros(n)
    found = np.zeros((n,bank.shape[1]))
    for ix in images(idx,hour):
        k,unit = (len(ix)+19)//20,idx[ix[0]]
        alerts[unit] += k
        chance[unit] += k*y[ix].mean()
        scores = bank[ix]
        cut = np.sort(scores,axis=0)[-k]
        top,tie = scores>cut,scores==cut
        share = (k-top.sum(0))/tie.sum(0)
        found[unit] += (top+tie*share)[y[ix]].sum(0)
    return alerts,chance,found


@njit
def event_counts(idx,edges,events,scores,a,c):
    """Count cells above and level with each observed split. Only its rank affects hits."""
    found = np.zeros((idx.max()+1,len(a)))
    for group in range(len(edges)-1):
        lo,hi = edges[group],edges[group+1]
        k = (hi-lo+19)//20
        # Loop over the image's positive cells, keeping the image-local scores in cache.
        for cell in range(lo,hi):
            if not events[cell]:
                continue
            unit = idx[cell]
            for j in range(len(a)):
                left,right = a[j],c[j]
                target = .5*(scores[left,cell]+scores[right,cell])
                above = tied = 0
                for other in range(lo,hi):
                    value = .5*(scores[left,other]+scores[right,other])
                    above += value>target
                    tied += value==target
                    if above==k:
                        break
                if above<k:
                    found[unit,j] += min(1.,(k-above)/tied)
    return found


def tally(idx,hour,y,scores):
    """Singles use the same column twice. Exclude the last column from all pairs."""
    b.require(np.isfinite(scores).all(),'Invalid cell scores')
    n = scores.shape[1]-1
    a,c = np.triu_indices(n,k=1)
    groups = images(idx,hour)
    order = np.concatenate(groups)
    sizes = np.array(list(map(len,groups)))
    edges = np.r_[0,sizes.cumsum()]
    units = idx[order[edges[:-1]]]
    budget = (sizes+19)//20
    chance = np.add.reduceat(y[order],edges[:-1])*budget/sizes
    singles = np.arange(n)
    found = event_counts(idx[order],edges,y[order],np.ascontiguousarray(scores[order].T),
                         np.r_[singles,a,n],np.r_[singles,c,n])
    return np.bincount(units,weights=budget).astype(int),np.bincount(units,weights=chance),found


def compare(names,groups,labels,found,counts,chance):
    """Each recording has equal weight regardless of the number of eligible cells."""
    rates = 1000*found/counts[:,None]
    assigned = 1000*chance/counts
    def gains(draws):
        table = draws@rates
        maxima = [table[:,:-1][:,ix].max(1) for ix in groups.values()]
        return table[:,[-1]]-np.column_stack([table[:,:len(names)],*maxima,draws@assigned])
    weights,mass = old.draws(len(counts))
    draws = np.vstack([gains(weights[k:k+192]) for k in range(0,len(weights),192)])
    dropped = gains((1-np.eye(len(counts)))/(len(counts)-1))
    point = rates.mean(0)
    outcomes = {}
    for j,key in enumerate([*names,*groups,'assignment']):
        if key=='assignment':
            winner,rate,detected = key,assigned.mean(),chance.sum()
        else:
            ix = np.arange(len(labels)-1)[groups[key]] if key in groups else np.array([j])
            col = ix[point[ix].argmax()]
            winner,rate,detected = labels[col],point[col],found[:,col].sum()
        outcomes[key] = dict(winner=winner,rate=rate,detected=detected,gain=point[-1]-rate,
                             bounds=old.limits(draws[:,j],mass),omissions=dropped[:,j].tolist())
    return outcomes


def assess(site,issued,summary):
    field,hour,lag,names,p,own,_ = prior.source(site,issued)
    units,idx,counts = np.unique(field,return_inverse=True,return_counts=True)
    b.require((len(lag),len(units))==b.SITES[site],'Panel size')
    labels,roster = prior.roster(names)
    groups = {k:roster[k] for k in ('full','singles','original','public','local')}
    labels.append('trust_cell')
    y = lag>0
    events = np.bincount(idx[y],minlength=len(counts))
    alerts,chance,found = tally(idx,hour,y,np.c_[p,own])
    previous_fixed = summary['matched']['fixed']
    matches = ['trust_cell','memory_joint',summary['comparisons']['history978']['winner']]
    np.testing.assert_allclose(found[:,[labels.index(k) for k in matches]].sum(0),
                               previous_fixed['found'],rtol=0.,atol=1.e-9)
    b.require(previous_fixed['alerts']==alerts.sum(),'Different workload')
    comparisons = compare(names,groups,labels,found,counts,chance)
    path = HOME/(site+'.npz')
    with path.open('xb') as f:
        np.savez(f,units=units,counts=counts,events=events,alerts=alerts,chance=chance,
                 labels=labels,found=found)
    print(site,'alerts',alerts.sum(),'events',events.sum(),'detected',found[:,-1].sum(),
          'gains',[(k,comparisons[k]['gain']) for k in groups],flush=True)
    return dict(file=b.digest(path),decisions=len(lag),events=int(y.sum()),alerts=int(alerts.sum()),
                detected=found[:,-1].sum(),rate=1000*np.mean(found[:,-1]/counts),comparisons=comparisons)


def run(pin):
    freeze(pin)
    issued = json.loads(previous('issued.json').read_text())
    review = json.loads(previous('verification.json').read_text())
    path = b.checked(previous('assessment/scores.json'),review['scores'])
    panels = json.loads(path.read_text())['panels']
    sites = {k:assess(k,issued,panels[k]['all']) for k in b.SITES}
    freeze(pin)
    print('Scores',save(HOME/'scores.json',dict(study=982,lock=pin,sites=sites)),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
