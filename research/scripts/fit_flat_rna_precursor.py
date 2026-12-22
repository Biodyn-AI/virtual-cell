"""Test precursor-informed turnover and cross-fitted response strength in the full MCF10A model."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from fit_erk_rna_response import solve
from fit_flat_rna_promoters import development_targets
from fit_flat_rna_transient import EARLY, Endpoint, ZEISEL, conditional_gains, log2_at, quadrature_grid
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.dusp6_feedback import ACTIVITY
from vhcell.e2f_cycle_promoters import DRIVER
from vhcell.flat_rna_promoters import apply_flat_promoters, constitutive_rates, gain_id
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.rna_kinetics_profiles import apply_turnover
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

FOCUS = 'AKT2 BAD BRAF CASP6 CCNB1 CCNE2 CDK2 CFLAR E2F1 FOXO3 MAPK3 MTOR PIK3CA PLCG2 RAF1 RASGRP3'.split()
STRENGTHS = (.25,.5,.75,1.)
FOLDS = (np.array([0,2,4]),np.array([1,3,5]))
PARENT_FIT = RESULTS/'flat90_transient_fit.json.gz'
PARENT_FIT_SHA = '72d96e5bf74b0d4b99e4ac11c041216e699dc70a6f6cd77dc68c16d0d7f4fe2d'
EARLY_SHA = '24e54efa7e92061d8dec00b1cd6c6c418f4640c35195b2eca2bc752edb201fa3'


def checked(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Development source digest mismatch: '+str(path))
    return read(path)


def forced_mature(minutes, precursor, rate):
    """Integrate exactly across each linear precursor segment in normalized concentration units."""
    times, levels = np.asarray(minutes,float),np.asarray(precursor,float)
    if (times.ndim != 1 or levels.shape != times.shape or len(times)<2 or times[0]!=0 or levels[0]!=1 or
            not np.isfinite(times).all() or not np.all(np.diff(times)>0) or not np.isfinite(levels).all() or
            not np.all(levels>0) or not np.isfinite(rate) or rate<=0):
        raise ValueError('Expected aligned positive baseline-normalized precursor and a positive per-minute rate')
    mature = [1.]
    for start,end,interval in zip(levels[:-1],levels[1:],np.diff(times)):
        response = -np.expm1(-rate*interval)
        ramp = 1-response/(rate*interval)
        mature.append(mature[-1]+(start-mature[-1])*response+(end-start)*ramp)
    return np.array(mature)


def effective_turnover(minutes, log_precursor, log_mature, native):
    precursor,observed = np.exp2(log_precursor),np.asarray(log_mature)
    if list(minutes)!=EARLY or observed.shape!=(len(EARLY),) or not np.isfinite(observed).all() or observed[0]!=0:
        raise ValueError('Expected complete baseline-relative mature RNA on the registered time grid')
    def residual(power):
        return np.log2(forced_mature(minutes,precursor,native*2**power))[1:]-observed[1:]
    def estimate(indices):
        def objective(power):
            return np.mean(residual(power)[indices]**2)+.0025*power**2
        interior = minimize_scalar(objective,method='bounded',bounds=(-2.,2.),options={'xatol':1e-7})
        if not interior.success:
            raise ValueError('Effective RNA relaxation fit failed')
        return float(min((-2.,interior.x,2.),key=objective))
    powers = [estimate(train) for train in FOLDS]
    alternate = np.concatenate([residual(p)[test] for p,test in zip(powers,FOLDS[::-1])])
    native_mae = float(np.mean(abs(residual(0.))))
    inferred_mae = float(np.mean(abs(alternate)))
    eligible = bool(native_mae-inferred_mae>=.02 and powers[0]*powers[1]>0 and max(map(abs,powers))<2.-1e-5)
    return dict(eligible=eligible,multiplier=2**estimate(np.arange(6)) if eligible else 1.,
                held_time_native_mae=native_mae,held_time_candidate_mae=inferred_mae,
                held_time_multipliers=[2**p for p in powers])


def select_strength(scores):
    best = min(scores.values())
    if scores[.5] <= best+.01:
        return .5
    return min(s for s,score in scores.items() if score<=best+.01)


def build_candidate(parent,slow,fast,rates,multipliers):
    source = apply_flat_promoters(parent,slow,transient=fast)
    return apply_turnover(source,rates,multipliers)


def rebuild_fit(calibration,expected):
    """Recreate a signed whole-cell model without reopening expression or challenge outcomes."""
    fit = checked(calibration,expected)
    parent,_ = combined_model()
    rates = constitutive_rates(parent,fit['gains'].keys())
    sbml = build_candidate(parent,fit['gains'],fit['transient_gains'],rates,fit['rate_multipliers'])
    if sha256(sbml.encode()).hexdigest()!=fit['sbml_sha256']:
        raise ValueError('Reconstructed SBML differs from its frozen digest')
    return sbml


def coupled_endpoints(rhs,genes,rates,multipliers,slow,fast):
    mrna = [rhs.species.index('m_'+g) for g in genes]
    promoter = [rhs.species.index('ag_'+g) for g in genes]
    scale = rhs.roadrunner['dusp6_activity_scale']
    fast_i,slow_i = rhs.species.index(ACTIVITY),rhs.species.index(DRIVER)
    birth = np.array([rates[g][1]*multipliers.get(g,1.) for g in genes])
    loss = np.array([rates[g][2]*multipliers.get(g,1.) for g in genes])
    prep = preincubate(rhs,48*3600,rtol=1e-9,atol=1e-14,sample_seconds=(18*3600,))
    ends = {}
    proxy_inputs = {}
    for label,minutes,initial,dose in [('early',EARLY,prep.y[:,-1],3.12),
                                       ('late',[0,1440],prep.y[:,1],1.56),('pbs',[0,1440],prep.y[:,1],0.)]:
        sol = solve(rhs,add_ligand_bolus(rhs.species,initial,'E',dose),minutes,1e-9,dense=True)
        if label=='early':
            for g,index in zip(genes,promoter):
                proxy_inputs[g] = sol.y[index],sol.y[slow_i]/scale,sol.y[fast_i]/scale
        ends[label] = []
        for j,minute in enumerate(minutes[1:],1):
            seconds,weights = quadrature_grid(minute)
            states = sol.sol(seconds)
            active = states[slow_i]/scale
            transient = (states[fast_i]-states[slow_i])/scale
            births = birth[:,None]*states[promoter]*np.exp(-loss[:,None]*(minute*60-seconds))*weights
            survival = initial[mrna]*np.exp(-loss*minute*60)
            ends[label].append(([Endpoint(a,b,active,transient) for a,b in zip(survival,births)],sol.y[mrna,j]))
    rows = {}
    errors = []
    for i,gene in enumerate(genes):
        late = (ends['late'][0][0][i],ends['pbs'][0][0][i])
        early = [(e[i],prep.y[mrna[i],-1]) for e,_ in ends['early']]
        actual = [np.log2(ends['late'][0][1][i]/ends['pbs'][0][1][i])]
        actual += [np.log2(m[i]/prep.y[mrna[i],-1]) for _,m in ends['early']]
        approx = [log2_at(slow[gene],fast[gene],*ep) for ep in [late,*early]]
        errors.extend(abs(np.asarray(actual)-approx))
        rows[gene] = late,early
    error = float(max(errors))
    if not np.isfinite(error) or error>2e-4:
        raise ValueError('Survival-integral replay failed against the whole-cell model: '+str(error))
    return rows,proxy_inputs,error


def amplitude_check(early_target,late_target,ends):
    scores = {}
    for strength in STRENGTHS:
        errors = []
        for g in FOCUS:
            target = early_target[g]
            if target is None:
                continue
            late,early = ends[g]
            for train,test in zip(FOLDS,FOLDS[::-1]):
                b,c = conditional_gains(.5*late_target[g],late,strength*target[train],[early[i] for i in train])
                errors.extend(abs(log2_at(b,c,*early[i])-target[i]) for i in test)
        if not errors:
            raise ValueError('No eligible focused target has mature RNA in development')
        scores[strength] = float(np.mean(errors))
    return {'pooled_held_time_mae':scores,'chosen_strength':select_strength(scores)}


def synthesis_log2(promoter,sustained,fast,b,c):
    promoter,sustained,fast = (np.asarray(v,float) for v in (promoter,sustained,fast))
    if (promoter.ndim!=1 or not len(promoter) or not np.all(promoter>0) or promoter.shape!=sustained.shape
            or sustained.shape!=fast.shape or not np.isfinite([promoter,sustained,fast]).all()):
        raise ValueError('Positive active promoter and finite aligned growth drivers are required')
    transient = fast-sustained
    return np.log2(promoter/promoter[0]) + (b*(sustained-sustained[0])+c*(transient-transient[0]))/np.log(2)


def joint_gate(input_native,input_joint,mature_native,mature_joint):
    return bool(input_native-input_joint>=.02 and mature_joint-mature_native<=.005)


def compare_input_fit(synthesis,mature,late_target,endpoints,drivers):
    late,early = endpoints
    errors = {k:[] for k in ('mature_prior','mature_joint','intronic_prior','intronic_joint')}
    for train,test in zip(FOLDS,FOLDS[::-1]):
        for name in ('prior','joint'):
            def extra(b,c):
                return (synthesis_log2(*drivers,b,c)[1:]-.5*synthesis)[train]
            b,c = conditional_gains(.5*late_target,late,.5*mature[train],[early[i] for i in train],
                                    additional_residual=extra if name=='joint' else None)
            errors['mature_'+name].extend(abs(log2_at(b,c,*early[i])-mature[i]) for i in test)
            errors['intronic_'+name].extend(abs(synthesis_log2(*drivers,b,c)[1:][test]-synthesis[test]))
    mae = {k:float(np.mean(v)) for k,v in errors.items()}
    return dict(held_time_mae=mae,eligible=joint_gate(mae['intronic_prior'],mae['intronic_joint'],
                                                      mae['mature_prior'],mae['mature_joint']))


def initialize():
    fit = checked(PARENT_FIT,PARENT_FIT_SHA)
    late = development_targets()
    curves = checked(ZEISEL,EARLY_SHA)['genes']
    early = {g:np.asarray(v['observed_log2'][1:]) if all(x is not None for x in v['observed_log2']) else None
             for g,v in curves.items()}
    parent,_ = combined_model()
    rates = constitutive_rates(parent,late.keys())
    return parent,rates,fit,early,late


def recalibrate(args):
    parent,rates,fit,early,late = initialize()
    slow,fast = fit['gains'].copy(),fit['transient_gains'].copy()
    if args.amplitude_only:
        sbml = build_candidate(parent,slow,fast,rates,{})
        if sha256(sbml.encode()).hexdigest()!=fit['sbml_sha256']:
            raise ValueError('Parent checksum mismatch')
        rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
        ends,_,error = coupled_endpoints(rhs,FOCUS,rates,{},slow,fast)
        return dict(**amplitude_check(early,late,ends),max_integral_log2_error=error,parent_sha256=fit['sbml_sha256'])
    if not all([args.pairs,args.pairs_sha,args.amplitude,args.amplitude_sha,args.sbml]):
        raise ValueError('Supply checked paired RNA, checked amplitude report and SBML output')
    pairs = checked(args.pairs,args.pairs_sha)
    amplitude = checked(args.amplitude,args.amplitude_sha)
    if amplitude['parent_sha256']!=fit['sbml_sha256'] or pairs['minutes']!=EARLY:
        raise ValueError('Unexpected parent or precursor time grid')
    turnover = {}
    for g,row in pairs['genes'].items():
        if g in rates and g!='CDH1' and row['eligible'] and row['dynamic_supported']:
            turnover[g] = effective_turnover(EARLY,row['precursor_log2'],row['exonic_log2'],rates[g][2]*60)
    multipliers = {g:v['multiplier'] for g,v in turnover.items() if v['eligible']}
    strength = amplitude['chosen_strength']
    genes = sorted(set(multipliers) | ({g for g in FOCUS if early[g] is not None} if strength!=.5 else set()))
    sbml = build_candidate(parent,slow,fast,rates,multipliers)
    joint = {}
    synthesis_targets = {}
    if args.primary_fit is not None:
        primary = checked(args.primary_fit,args.primary_sha)
        if primary['precursor_sha256']!=args.pairs_sha or primary['amplitude_sha256']!=args.amplitude_sha:
            raise ValueError('Secondary fit requires the same paired evidence and amplitude development protocol')
        slow,fast = primary['gains'].copy(),primary['transient_gains'].copy()
        sbml = build_candidate(parent,slow,fast,rates,multipliers)
        if sha256(sbml.encode()).hexdigest()!=primary['sbml_sha256']:
            raise ValueError('Secondary fit could not reconstruct the primary whole-cell candidate')
        synthesis_targets = {g:np.asarray(pairs['genes'][g]['precursor_log2'][1:]) for g in turnover if early[g] is not None}
        if synthesis_targets:
            screening_rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
            ends,drivers,_ = coupled_endpoints(screening_rhs,sorted(synthesis_targets),rates,multipliers,slow,fast)
            joint = {g:compare_input_fit(syn,early[g],late[g],ends[g],drivers[g]) for g,syn in synthesis_targets.items()}
        genes = sorted(g for g in joint if joint[g]['eligible'])
    trace = []
    if genes:
        rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
        for iteration in range(40):
            for g in genes:
                rhs.roadrunner[gain_id(g)] = slow[g]
                rhs.roadrunner['flat_transient_gain_'+g] = fast[g]
            endpoints,proxy_inputs,error = coupled_endpoints(rhs,genes,rates,multipliers,slow,fast)
            updates = {}
            for g in genes:
                target = None if early[g] is None else early[g]*(strength if g in FOCUS else .5)
                late_ep,early_ep = endpoints[g]
                def extra(b,c):
                    return synthesis_log2(*proxy_inputs[g],b,c)[1:]-.5*synthesis_targets[g]
                updates[g] = conditional_gains(.5*late[g],late_ep,target,early_ep,
                                               additional_residual=extra if g in synthesis_targets else None)
            delta = max(max(abs(slow[g]-b),abs(fast[g]-c)) for g,(b,c) in updates.items())
            trace.append(dict(iteration=iteration,max_gain_update=delta,max_integral_log2_error=error))
            print(trace[-1],flush=True)
            if delta<.002:
                break
            for g,(b,c) in updates.items():
                slow[g],fast[g] = .5*(slow[g]+b),.5*(fast[g]+c)
        else:
            raise ValueError('Coupled candidate did not converge')
        sbml = build_candidate(parent,slow,fast,rates,multipliers)
    with args.sbml.open('x') as stream:
        stream.write(sbml)
    return dict(parent_sha256=fit['sbml_sha256'],sbml_sha256=sha256(sbml.encode()).hexdigest(),
                precursor_sha256=args.pairs_sha,amplitude_sha256=args.amplitude_sha,turnover=turnover,
                rate_multipliers=multipliers,chosen_strength=strength,adjusted=genes,gains=slow,transient_gains=fast,
                iterations=trace,development={'early':EARLY_SHA,'parent_fit':PARENT_FIT_SHA},
                **({'joint_evidence':joint,'primary_fit_sha256':args.primary_sha} if args.primary_fit is not None else {}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--amplitude-only',action='store_true')
    action.add_argument('--rebuild-fit',type=Path)
    p.add_argument('--fit-sha')
    p.add_argument('--pairs',type=Path)
    p.add_argument('--pairs-sha')
    p.add_argument('--amplitude',type=Path)
    p.add_argument('--amplitude-sha')
    p.add_argument('--sbml',type=Path)
    p.add_argument('--primary-fit',type=Path)
    p.add_argument('--primary-sha')
    args = p.parse_args()
    if args.rebuild_fit is not None:
        rebuilt = rebuild_fit(args.rebuild_fit,args.fit_sha)
        with args.output.open('x') as stream:
            stream.write(rebuilt)
    else:
        write(args.output,recalibrate(args))
