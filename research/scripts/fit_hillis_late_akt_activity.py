"""Infer two effective PI3K activity intervals from normalized AKT while propagating the full cell state."""
from math import isfinite
from pathlib import Path

from forecast_alpelisib_basal_pip3 import FIT, residual
from forecast_hillis_alpelisib_akt import OUT as PRIOR, STARVATION
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

OBSERVED=RESULTS/'hillis_alpelisib_s473_external_score.json.gz'
PLAN=ROOT/'docs/HILLIS_AKT_LATE_ACTIVITY_PLAN.md'
OUT=RESULTS/'hillis_akt_effective_class_i_late_bounds.json.gz'


def equivalent_dose(activity, reference):
    require(0<=activity<=1 and 0<reference<1, 'Invalid one-site residual')
    return (1/activity-1)*reference/(1-reference) if activity else None


def attain(measure, target):
    from scipy.optimize import brentq
    require(isfinite(target) and target>0, 'Invalid measured treatment ratio')
    ends=[measure(0.),measure(1.)]
    if (ends[0]-target)*(ends[1]-target)<=0:
        fraction=brentq(lambda f:measure(f)-target,0.,1.,xtol=2e-7);bracketed=True
    else:
        fraction=float(min(range(2),key=lambda i:abs(ends[i]-target)));bracketed=False
    return dict(target=target,endpoint_ratios=ends,bracketed=bracketed,activity=fraction,attained=measure(fraction))


def fit():
    import numpy as np
    import libsbml
    from forecast_accornero_akt import DUAL,source_ledger
    from forecast_benary_single_cell import kinase_targets
    from forecast_cdkn1b_akt import model_xml
    from forecast_class_i_a66 import class_i_targets
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import trajectory
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    prior=read_json(PRIOR);source=read_json(OBSERVED)['source'];anchor=read_json(FIT)['fraction']
    reference=residual(8.,anchor);tol=1e-8;xml=model_xml()
    from hashlib import sha256
    require(sha256(xml.encode()).hexdigest()==prior['model_sha256'], 'Changed native simulator')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    ledger,_=source_ledger(model);receptor=class_i_targets(kinase_targets(model)['PI3K'])
    output={}
    for label,base in [('native',1.),('starvation_basal',read_json(STARVATION)['fit']['activity'])]:
        rhs=ConcentrationRHS(xml,{s:1722. if s=='INS' else 0. for s in LIGANDS})
        rhs.roadrunner['k1811']=5e-6*base
        ready=solve(rhs,rhs.initial_state.copy(),[0,1440],tol).y[:,-1]
        def weights(names):
            a=np.zeros(len(rhs.species))
            for species in names:a[rhs.species.index(species)]=ledger[species]['volume_liters']
            return a
        site=weights(DUAL);total=weights(ledger)
        def occupied(state):return float((site@state)/(total@state))
        def set_rates(activity):
            for rate,nominal in receptor.values():rhs.roadrunner[rate]=activity*nominal
        pre={}
        def first(activity):
            if activity not in pre:
                set_rates(activity)
                treated=solve(rhs,ready,[0,10],tol).y[:,-1]
                states=trajectory(rhs,treated,'E',1.56,[0,5,1440],tol)
                pre[activity]=dict(acute=occupied(states[:,1]),late=occupied(states[:,-1]),state=states[:,-1].copy())
            return pre[activity]
        v=first(1.)
        terminal={}
        def last(early,late):
            key=(early,late)
            if key not in terminal:
                origin=first(early)['state'];set_rates(late)
                end=solve(rhs,origin,[0,1440],tol).y[:,-1]
                terminal[key]=occupied(end)
            return terminal[key]
        v48=last(1.,1.)
        from_prior=prior['arms'][label]['ratios']['certain']
        require(max(abs(a-b) for a,b in zip(from_prior[1:],[first(reference)['acute']/v['acute'],
            first(reference)['late']/v['late'],last(reference,reference)/v48]))<1e-5,'Failed original protocol replay')
        donor=source['S2B']['cases'];external=source['S3B']['cases']
        early=attain(lambda f:first(f)['late']/v['late'],donor['1440']['ratio']);f=early['activity']
        targets={'S2B_median':donor['2880']['ratio'],'S3B_lower':external['2880']['unpaired_envelope'][0],
                 'S3B_upper':external['2880']['unpaired_envelope'][1]}
        late={k:attain(lambda g:last(f,g)/v48,y) for k,y in targets.items()}
        for item in [early,*late.values()]:item['effective_equivalent_uM']=equivalent_dose(item['activity'],anchor)
        def ratios(g):return {5:first(f)['acute']/v['acute'],1440:first(f)['late']/v['late'],2880:last(f,g)/v48}
        constant=ratios(f);adapting=ratios(late['S2B_median']['activity'])
        errors={arm:{panel:{t:abs(values[int(t)]-y['ratio']) for t,y in collection['cases'].items()}
                     for panel,collection in source.items()} for arm,values in [('early_constant',constant),('two_intervals',adapting)]}
        output[label]=dict(early=early,late=late,constant_early_forecast=constant,two_interval_forecast=adapting,
                           errors=errors,prespecified_8uM_reference=reference)
    return dict(arms=output,model_sha256=prior['model_sha256'],tol=tol,
                source_sha256={p.name:sha(p) for p in [FIT,PRIOR,OBSERVED,STARVATION,PLAN,Path(__file__)]})


if __name__=='__main__':
    save(OUT,fit())
