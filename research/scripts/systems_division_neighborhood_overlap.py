"""Exploratory count on the frozen study 966 field. No fitted or changed forecasts."""
import json
import sys
import numpy as np
from scripts import systems_division_neighborhood as m
from scripts import systems_division_renewal_score as score
from scripts import systems_division_renewal_verify as check


def better(values,reference):
    mean=values.mean(0)
    return mean[reference]-mean>1.e-14


def fixed(old,current):
    draws,mass=score.draws(len(old))
    delta=old-current
    boot=draws@delta
    cost=draws@old
    zero=int(mass[cost<=0].sum())
    direct=np.repeat(boot,mass)
    limits=score.limits(boot,mass)
    for k,bounds in check.intervals(direct).items():
        np.testing.assert_allclose(limits[k],bounds,rtol=0.,atol=2.e-12)
    omissions=(delta.sum()-delta)/(len(delta)-1)
    return dict(gain=float(delta.mean()),brier=float(current.mean()),absolute=limits,
                pct=float(100*delta.sum()/old.sum()) if old.sum()>0 else None,undefined=zero,
                relative=score.limits(100*boot/cost,mass) if not zero else None,omissions=omissions.tolist())


def run(pin):
    folder=m.HOME/'assessment'
    summary=json.loads(m.b.checked(folder/'scores.json',pin).read_text())
    m.freeze(summary['lock'])
    assert summary['study']==966
    sites=list(m.b.SITES)
    selected={summary['panels'][s]['all']['comparisons']['full']['winner'] for s in sites[:2]}
    improved={}
    contrasts={}
    # Inspect the two primary panels first, and retain only selected columns
    # once the overlap is known. A second pass also covers all sensitivities.
    def losses(site,mask):
        name=f'{site}_{mask}.npz'
        with np.load(m.b.checked(folder/name,summary['files'][name])) as z:
            names=z['labels'].tolist()+[m.NAMES[-1]]
            values=np.column_stack([z['loss'],z['candidate']])
        assert len(names)==len(set(names))==48517
        return names,values
    for site in sites[:2]:
        names,values=losses(site,'all')
        previous=summary['panels'][site]['all']['comparisons']['history954']
        index=names.index(previous['winner'])
        assert abs(values[:,index].mean()-previous['brier'])<1.e-12
        entrants={names[j] for j in np.flatnonzero(better(values,index))}
        with np.load(m.previous(f'assessment/{site}_all.npz')) as prior:
            earlier=set(prior['labels'].tolist())|{'surprise_state'}
            assert len(earlier)==44851 and not entrants.intersection(earlier)
        means=np.array([sum(v)/len(v) for v in values.T])
        minimum=min(v for name,v in zip(names,means,strict=True) if name in earlier)
        assert entrants=={k for k,v in zip(names,means,strict=True) if minimum-v>1.e-14}
        improved[site]=sorted(entrants)
        del values
    common=set.intersection(*(set(entries) for entries in improved.values()))
    for site in sites:
        for mask in ('all','resolved'):
            names,values=losses(site,mask)
            previous=summary['panels'][site][mask]['comparisons']['history954']['winner']
            old=values[:,names.index(previous)]
            gains={name:fixed(old,values[:,names.index(name)]) for name in sorted(selected|common)}
            contrasts[site+'_'+mask]=dict(previous=previous,contrasts=gains)
            del values
    report=dict(post_hoc=True,study=966,scores=pin,primary_below_previous=improved,
                common=sorted(common),comparisons=contrasts)
    print('Overlap',m.save(m.HOME/'overlap.json',report),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
