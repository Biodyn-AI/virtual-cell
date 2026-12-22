"""Test whether one starvation-specific basal synthesis rate can recover the untreated AKT range."""
from math import exp, log, sqrt
from pathlib import Path

from forecast_alpelisib_basal_pip3 import FIT, arm_ratios
from score_alpelisib_basal_s473 import OUT as DONOR
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

PLAN = ROOT/'docs/STARVED_AKT_DYNAMIC_RANGE_PLAN.md'
OUT = RESULTS/'starved_akt_dynamic_range_forecast.json.gz'


def fit_log_activity(untreated_fold, target):
    from scipy.optimize import brentq
    grid = {b:untreated_fold(b) for b in (0.01, sqrt(.001), .1, sqrt(.1), 1.)}
    require(target > 1 and all(y > 0 for y in grid.values()), 'Invalid untreated response')
    for (low, a), (high, b) in zip(grid.items(), list(grid.items())[1:]):
        if (a-target)*(b-target) <= 0:
            activity = exp(brentq(lambda x:log(untreated_fold(exp(x))/target), log(low), log(high), xtol=1e-6))
            return dict(attainable=True, activity=activity, scanned=grid)
    nearest = min(grid, key=lambda b:abs(log(grid[b]/target)))
    return dict(attainable=False, activity=nearest, scanned=grid)


def quantities(vehicle, drug):
    ratios = arm_ratios(vehicle, drug)
    require(drug['mock'] > 0, 'Unidentifiable treated fold')
    return dict(**ratios, vehicle_EGF_fold=vehicle['EGF']/vehicle['mock'], drug_EGF_fold=drug['EGF']/drug['mock'])


def fit():
    from forecast_class_i_a66 import build_context, forecast
    from fit_erk_rna_response import solve
    calibration = read_json(FIT)
    observed = read_json(DONOR)['summaries']['loading_normalized']['arm_means']
    donor = quantities({'mock':observed['D-0'], 'EGF':observed['D-1']},
                       {'mock':observed['B-0'], 'EGF':observed['B-1']})
    require(abs(donor['vehicle_EGF_fold']-33.09877453154869) < 1e-8 and
            abs(calibration['fraction']-.3004809984) < 1e-8, 'Different donor or class-I fit')
    clocks=[0,1,5,15]
    def context_at(tolerance):
        context=build_context(tolerance)
        rhs=context[0]
        baseline=float(rhs.roadrunner['k1811'])
        require(baseline==5e-6, 'Different native basal rate')
        def prepare(activity):
            for rate, initial in context[2].values(): rhs.roadrunner[rate]=initial
            rhs.roadrunner['k1811']=activity*baseline
            # A change in starvation physiology must be present throughout withdrawal.
            ready=solve(rhs,rhs.initial_state.copy(),[0,18*60],tolerance).y[:,-1]
            return (rhs,ready,*context[2:])
        def amounts(ready, residual, times):
            values=forecast(ready,residual,tolerance,times)
            return {signal:{arm:row[signal] for arm,row in values.items()}
                    for signal in ('ppAKT_nmol','PIP3_total_nmol')}
        return prepare,amounts,context[-1]
    prepare,amounts,signature=context_at(1e-7)
    cached={}
    def untreated(activity):
        if activity not in cached:
            stocks=amounts(prepare(activity),1.,[0,1])['ppAKT_nmol']
            cached[activity]=stocks['EGF'][-1]/stocks['mock'][-1]
        return cached[activity]
    fit_record=fit_log_activity(untreated,donor['vehicle_EGF_fold'])
    def evaluate(prepare,amounts,activity):
        ready=prepare(activity)
        v=amounts(ready,1.,clocks);d=amounts(ready,calibration['fraction'],clocks)
        measures={}
        for signal in v:
            # Both EGF and mock have identical stock at the instant of stimulation.
            measures[signal]={t:quantities({a:x[i] for a,x in v[signal].items()},
                                           {a:x[i] for a,x in d[signal].items()})
                              for i,t in enumerate(clocks) if t>0}
        return dict(vehicle_amounts=v,drug_amounts=d,metrics=measures)
    activities={'native':1.,'starvation_basal':fit_record['activity']}
    standard={label:evaluate(prepare,amounts,value) for label,value in activities.items()}
    precise_prepare,precise_amounts,signature2=context_at(1e-9)
    require(signature==signature2, 'Native SBML changed between solver settings')
    tight={label:evaluate(precise_prepare,precise_amounts,value) for label,value in activities.items()}
    delta=max(abs(log(tight[label]['metrics'][s][t][m]/a))
              for label,arm in standard.items() for s,row in arm['metrics'].items() for t,v in row.items() for m,a in v.items())
    require(delta < 1e-3, 'Unstable positive condition effects')
    return dict(fit=fit_record,source_sha256={p.name:sha(p) for p in [DONOR,FIT,PLAN,Path(__file__)]},
                model_sha256=signature,minutes=clocks,drug_receptor_activity=calibration['fraction'],
                donor_naive_repeat=donor,standard=standard,tight=tight,max_log_solver_difference=delta)


if __name__=='__main__':
    save(OUT,fit())
