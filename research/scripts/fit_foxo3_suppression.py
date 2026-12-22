"""Fit the registered single-gene FOXO3 suppressive-input arm in held-study and all-study runs."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from fit_erk_rna_response import solve
from fit_flat_rna_precursor import PARENT_FIT, PARENT_FIT_SHA, build_candidate, checked
from fit_flat_rna_promoters import development_targets
from fit_flat_rna_transient import Endpoint, log2_at, quadrature_grid
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from predict_egf_glycolysis import scaled
from vhcell.dusp6_feedback import ACTIVITY
from vhcell.e2f_cycle_promoters import DRIVER
from vhcell.flat_rna_promoters import apply_flat_promoters, constitutive_rates, gain_id
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PROTOCOLS = {'GSE69822':(18,1.56),'GSE53405':(18,1.56),'GSE6784':(24,3.12),'GSE33538':(24,3.12)}
GENE = 'FOXO3'


def suppressive_gains(target,late,studies):
    def slow(c):
        def gap(b):
            return log2_at(b,c,*late)-target
        if gap(-8.)*gap(8.)<=0:
            return brentq(gap,-8.,8.,xtol=1e-8)
        return min((-8.,8.),key=lambda b:abs(gap(b)))
    def loss(c):
        b = slow(c)
        errors = [np.mean([(log2_at(b,c,*e)-y)**2 for e,y in zip(endpoints,measurements)])
                  for endpoints,measurements in studies.values()]
        return np.mean(errors)+.0025*c*c
    estimate = minimize_scalar(loss,method='bounded',bounds=(-4.,0.),options={'xatol':1e-7})
    if not estimate.success:
        raise ValueError('FOXO3 suppressive fit failed')
    c = float(min((-4.,estimate.x,0.),key=loss))
    return slow(c),c


def study_error(held,others,candidate,parent):
    times = held['minutes']
    indices = [i for i,t in enumerate(times) if 30<=t<=120]
    observed = np.array(held['observed'])[indices]
    tt = np.array(times)[indices]
    if not others or any(o['minutes'][0]>tt.min() or o['minutes'][-1]<tt.max() for o in others):
        raise ValueError('Borrowed-study interpolation would extrapolate at a held measurement')
    borrowed = np.mean([np.interp(tt,o['minutes'],o['observed']) for o in others],axis=0)
    prior = np.array(held['observed'])[np.array(indices)-1]
    predictions = dict(candidate=candidate,parent=parent,constant=np.zeros(len(tt)),persistence=prior,
                       other_study_mean=borrowed)
    return {name:float(np.mean(abs(np.asarray(p)-observed))) for name,p in predictions.items()}


def survival_grid(minute,refinement):
    if refinement==1:
        return quadrature_grid(minute)
    # Retain four Gauss nodes per panel while multiplying the number of panels over this endpoint.
    nodes,weights = quadrature_grid(minute*refinement)
    return nodes/refinement,weights/refinement


def trajectories(rhs,rate,studies,b,c,rtol,*,refinement=1):
    mrna,promoter,slow_i,fast_i = (rhs.species.index(v) for v in ('m_FOXO3','ag_FOXO3',DRIVER,ACTIVITY))
    scale = rhs.roadrunner['dusp6_activity_scale']
    prep = preincubate(rhs,24*3600,rtol=rtol,atol=1e-14,sample_seconds=(18*3600,))
    endpoints,levels,full = {},{}, {'prep':prep.y}
    baseline = {18:float(prep.y[mrna,1]),24:float(prep.y[mrna,2])}
    birth,loss = rate
    for h,d,arm in ((18,1.56,'early18'),(24,3.12,'early24'),(18,1.56,'late'),(18,0.,'pbs')):
        cohorts = [s for s,pair in PROTOCOLS.items() if pair==(h,d)] if arm.startswith('early') else []
        times = ([0,*sorted({t for s in cohorts for t in studies[s]['minutes'] if 30<=t<=120})] if cohorts else [0,1440])
        initial = prep.y[:,1 if h==18 else 2]
        sol = solve(rhs,add_ligand_bolus(rhs.species,initial,'E',d),times,rtol,dense=True)
        full[arm] = sol.y
        for j,minute in enumerate(times[1:],1):
            seconds,weights = survival_grid(minute,refinement)
            states = sol.sol(seconds)
            slow = states[slow_i]/scale
            transient = states[fast_i]/scale-slow
            births = birth*states[promoter]*np.exp(-loss*(minute*60-seconds))*weights
            ep = Endpoint(initial[mrna]*np.exp(-loss*minute*60),births,slow,transient)
            endpoints[arm,minute] = ep
            levels[arm,minute] = float(sol.y[mrna,j])
    late = endpoints['late',1440],endpoints['pbs',1440]
    actual_late = float(np.log2(levels['late',1440]/levels['pbs',1440]))
    error = abs(log2_at(b,c,*late)-actual_late)
    pairs,forecasts = {},{}
    for s,(h,_) in PROTOCOLS.items():
        times = studies[s]['minutes']
        indices = [i for i,t in enumerate(times) if 30<=t<=120]
        arm = 'early'+str(h)
        ss = [(endpoints[arm,times[i]],baseline[h]) for i in indices]
        observed = [studies[s]['observed'][i] for i in indices]
        forecasts[s] = [float(np.log2(levels[arm,times[i]]/baseline[h])) for i in indices]
        error = max(error,max(abs(log2_at(b,c,*ep)-v) for ep,v in zip(ss,forecasts[s])))
        pairs[s] = ss,observed
    if np.isfinite(error) and error>2e-4 and refinement<4:
        return trajectories(rhs,rate,studies,b,c,rtol,refinement=2*refinement)
    if not np.isfinite(error) or error>2e-4:
        raise ValueError('FOXO3 survival reconstruction failed: '+str(error))
    return late,pairs,forecasts,baseline,actual_late,float(error),full


def turnover_factor(evidence,trained):
    studies = [evidence['cohorts'][s] for s in trained]
    limits = [bound['largest_compatible_half_life_min'] for bound in studies if bound and bound['excess_log2']>.1]
    return min(2.,max(1.,evidence['native_minutes']/min(limits))) if limits else 1.


def fit(args):
    donor = checked(PARENT_FIT,PARENT_FIT_SHA)
    source = read(RESULTS/'flat90_targeted_direction.json.gz')
    studies = {s:{'minutes':row['registered_minutes'],'observed':row['registered_log2']}
               for s,row in source['genes'][GENE]['own_t0'].items()}
    if set(studies)!=set(PROTOCOLS) or any(not np.isfinite(list(r['observed'])).all() for r in studies.values()):
        raise ValueError('Incomplete registered FOXO3 development data')
    trained = [s for s in PROTOCOLS if s!=args.held]
    target = .5*development_targets()[GENE]
    parent,_ = combined_model()
    slow,fast = donor['gains'].copy(),donor['transient_gains'].copy()
    source_model = apply_flat_promoters(parent,slow,transient=fast)
    if sha256(source_model.encode()).hexdigest()!=donor['sbml_sha256']:
        raise ValueError('FOXO3 fit parent mismatches its sealed SBML')
    native = constitutive_rates(parent,slow)
    rates = native[GENE][1:]
    multipliers = {}
    prior_fit = None
    if args.turnover is not None:
        evidence = checked(args.turnover,args.turnover_sha)
        prior_fit = checked(args.suppression,args.suppression_sha)
        if prior_fit['held']!=args.held or prior_fit['training']!=trained or prior_fit['parent_sha256']!=donor['sbml_sha256']:
            raise ValueError('Require the corresponding signed suppression-only fold')
        factor = turnover_factor(evidence,trained)
        multipliers = {GENE:factor} if factor!=1. else {}
        rates = tuple(k*factor for k in rates)
        slow,fast = prior_fit['gains'].copy(),prior_fit['transient_gains'].copy()
        source_model = build_candidate(parent,slow,fast,native,multipliers)
    rhs = ConcentrationRHS(source_model,dict.fromkeys(LIGANDS,0.))
    b,c = slow[GENE],fast[GENE]
    trace = []
    for iteration in range(40):
        rhs.roadrunner[gain_id(GENE)],rhs.roadrunner['flat_transient_gain_'+GENE] = b,c
        late,all_pairs,forecasts,baseline,actual,error,standard = trajectories(rhs,rates,studies,b,c,1e-9)
        if iteration==0:
            parent_forecasts,parent_baseline = ((forecasts,baseline) if prior_fit is None else
                                               (prior_fit['parent_predicted_log2'],prior_fit['parent_prepared_FOXO3_nM']))
        new_b,new_c = suppressive_gains(target,late,{s:all_pairs[s] for s in trained})
        delta = max(abs(new_b-b),abs(new_c-c))
        trace.append(dict(iteration=iteration,max_change=delta,integral_log2_error=error))
        print(args.held or 'all',iteration,delta,flush=True)
        if delta<.002 and c<=0:
            break
        b,c = (b+new_b)/2,(c+new_c)/2
    else:
        raise ValueError('FOXO3 feedback failed to converge')
    slow[GENE],fast[GENE] = b,c
    model = build_candidate(parent,slow,fast,native,multipliers)
    # Use an independently instantiated receiver for the tight full-state replay.
    tight_rhs = ConcentrationRHS(model,dict.fromkeys(LIGANDS,0.))
    _,_,forecasts,baseline,actual,error,tight = trajectories(tight_rhs,rates,studies,b,c,1e-11)
    precision = {k:scaled(np,standard[k],v,1e-9) for k,v in tight.items()}
    if max(precision.values())>1 or abs(actual-target)>.02:
        raise ValueError('FOXO3 full-state replay or late anchor failed')
    if args.sbml:
        with args.sbml.open('x') as stream:
            stream.write(model)
    scores = {s:study_error(studies[s],[studies[t] for t in trained if t!=s],forecasts[s],parent_forecasts[s])
              for s in ([args.held] if args.held else PROTOCOLS)}
    return dict(gene=GENE,held=args.held,training=trained,gains=slow,transient_gains=fast,rate_multipliers=multipliers,
                sbml_sha256=sha256(model.encode()).hexdigest(),parent_sha256=donor['sbml_sha256'],
                source_sha256=source['source_sha256'],predicted_log2=forecasts,parent_predicted_log2=parent_forecasts,
                errors=scores,prepared_FOXO3_nM=baseline,parent_prepared_FOXO3_nM=parent_baseline,
                matched_24h_log2=actual,matched_target_log2=target,survival_log2_error=error,
                full_state_precision=precision,iterations=trace,
                **(dict(turnover_sha256=args.turnover_sha,prior_suppression_fit_sha256=args.suppression_sha) if prior_fit is not None else {}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--held',choices=PROTOCOLS)
    p.add_argument('--sbml',type=Path)
    p.add_argument('--turnover',type=Path)
    p.add_argument('--turnover-sha')
    p.add_argument('--suppression',type=Path)
    p.add_argument('--suppression-sha')
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    write(args.output,fit(args))
