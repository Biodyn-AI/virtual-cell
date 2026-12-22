"""Descriptive leader comparisons in the two completed 974 assessments."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.systems_growth_surface_contrast import checked

OUT = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-19-systems-growth-consensus')


def against(z,reselected,fixed):
    def compare(x,draws):
        omission = x[1:nd]
        return dict(positive=int((omission>1.e-10).sum()),worst=float(omission.min()),
                    interval97_5=np.percentile(draws,[1.25,98.75]).tolist())
    ix = z['groups'].tolist().index
    nd,k = len(z['omissions']),z['winners'].shape[1]
    a,b,c = [ix(t) for t in (reselected,fixed,'expanded_winner')]
    assert a<k<=min(b,c)
    point = z['gains'][:,b]-z['gains'][:,c]
    repeated = z['gains'][:,a]-z['gains'][:,c]
    np.testing.assert_allclose(point[0],repeated[0],atol=1.e-10,rtol=0.)
    long = z['fixed_draws'][:,b-k]-z['fixed_draws'][:,c-k]
    return dict(gain=float(point[0]),omissions=nd-1,fixed=compare(point,long),
                reselected=compare(repeated,repeated[nd:]))


def report(folder,pin):
    scores = json.loads(checked(folder/'scores/summary.json',pin).read_text())
    linked = scores['study']=='974L'
    panels,losses = {},{}
    for panel,r in scores['panels'].items():
        name = panel+'.npz'
        with np.load(checked(folder/'scores'/name,scores['files'][name])) as f:
            z = dict(f)
        groups = r['groups']
        primary = against(z,'previous','previous_winner')
        original = against(z,'974_previous','previous968') if linked else primary
        initial = groups['previous968' if linked else 'previous_winner']['winner']
        winner = groups['expanded_winner']['winner']
        losses[panel] = dict(zip(z['names'].tolist(),z['mae'],strict=True))
        np.testing.assert_allclose(original['gain'],losses[panel][initial]-losses[panel][winner],
                                   atol=1.e-10,rtol=0.)
        panels[panel] = dict(leader=winner,original=initial,vs_previous=primary,vs_968=original)
    for site,other in [('FF','FG'),('FG','FF')]:
        k = site+'_date'
        prior,winner = panels[k]['original'],panels[k]['leader']
        terms = {}
        for subset in ('single','multiple'):
            name = site+'_'+subset
            ratio = scores['panels'][name]['pairs']/scores['panels'][k]['pairs']
            terms[subset] = ratio*(losses[name][prior]-losses[name][winner])
        np.testing.assert_allclose(sum(terms.values()),panels[k]['vs_968']['gain'],atol=1.e-10,rtol=0.)
        panels[k]['contributions'] = terms
        alt = other+'_date'
        panels[k]['other_mae'] = losses[alt][winner]
        panels[k]['other_gain_vs_968'] = losses[alt][panels[alt]['original']]-losses[alt][winner]
    return dict(study=scores['study'],scores=pin,panels=panels)


if __name__=='__main__':
    results = [report(folder,pin) for folder,pin in zip([OUT,OUT/'linked'],sys.argv[1:],strict=True)]
    with (OUT/'winners.json').open('x') as out:
        json.dump(dict(post_hoc=True,results=results),out,indent=2,allow_nan=False)
        out.write('\n')
