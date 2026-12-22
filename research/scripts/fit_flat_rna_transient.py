"""Fit a transient ERK/RSK response to Zeisel while anchoring sustained RNA to matched 24h data."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from numbers import Real

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from fit_flat_rna_promoters import PINS, development_targets
from fit_erk_rna_response import solve
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.dusp6_feedback import ACTIVITY
from vhcell.e2f_cycle_promoters import DRIVER
from vhcell.flat_rna_promoters import PANEL_SHA, PARENT_SHA, apply_flat_promoters, constitutive_rates, gain_id
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

EARLY = [0,20,40,60,120,240,480]
ARM = 'flat90_transient'
ZEISEL = RESULTS/'flat90_gse24391_score.json.gz'


@dataclass
class Endpoint:
    initial: float
    births: np.ndarray
    slow: np.ndarray
    transient: np.ndarray


def log2_at(slow_gain, fast_gain, egf, reference):
    def concentration(endpoint):
        if isinstance(endpoint,Real):
            return endpoint
        return endpoint.initial + endpoint.births @ np.exp(slow_gain*endpoint.slow + fast_gain*endpoint.transient)
    return np.log2(concentration(egf)/concentration(reference))


def conditional_gains(target, late, early_log2, early, *, additional_residual=None):
    def solve_slow(fast):
        def discrepancy(slow):
            return log2_at(slow,fast,*late)-target
        low, high = discrepancy(-8.), discrepancy(8.)
        if low*high <= 0:
            return brentq(discrepancy,-8.,8.,xtol=1e-8)
        return -8. if abs(low)<=abs(high) else 8.

    if early_log2 is None:
        return solve_slow(0.),0.

    def objective(fast):
        slow = solve_slow(fast)
        residual = [log2_at(slow,fast,*endpoint)-target for endpoint,target in zip(early,early_log2)]
        if additional_residual is not None:
            residual.extend(additional_residual(slow,fast))
        return np.mean(np.square(residual)) + .01*fast**2

    fitted = minimize_scalar(objective,method='bounded',bounds=(-4.,4.),options={'xatol':1e-6})
    if not fitted.success:
        raise ValueError('Transient promoter gain optimization failed')
    fast = float(min((-4.,fitted.x,4.),key=objective))
    return solve_slow(fast),fast


def quadrature_grid(minute):
    # Choosing equal-width panels separately for each readout places the
    # integration boundary exactly at the observational endpoint.
    count = int(np.ceil(minute/30))
    halfwidth = minute*30/count
    nodes,weights = np.polynomial.legendre.leggauss(4)
    seconds = (np.arange(count)[:,None]*2*halfwidth + (nodes+1)*halfwidth).ravel()
    return seconds,np.tile(weights*halfwidth,count)


def calibration(zeisel_sha):
    if sha256(ZEISEL.read_bytes()).hexdigest() != zeisel_sha:
        raise ValueError('Locked Zeisel development data checksum mismatch')
    zero_to_eight = read(ZEISEL)
    if zero_to_eight['series'] != 'GSE24391' or zero_to_eight['minutes'] != EARLY:
        raise ValueError('Unexpected Zeisel training protocol')
    observed = development_targets()
    genes = list(observed)
    early_targets = {}
    for gene in genes:
        row = zero_to_eight['genes'][gene]['observed_log2']
        if len(row) != len(EARLY):
            raise ValueError('Incomplete Zeisel time labels')
        early_targets[gene] = np.array(row[1:])*0.5 if all(t is not None and np.isfinite(t) for t in row) else None
    parent,_ = combined_model()
    prior_path = RESULTS/'flat90_shrunk_fit.json.gz'
    if sha256(prior_path.read_bytes()).hexdigest() != '67063c30b51a79b64145e496de8c4a769b5f5604d03ecc090a7723133f9ef86e':
        raise ValueError('Unexpected sustained reference fit')
    slow = read(prior_path)['gains']
    fast = dict.fromkeys(genes,0.)
    rhs = ConcentrationRHS(apply_flat_promoters(parent,slow,transient=fast),dict.fromkeys(LIGANDS,0.))
    rates = constitutive_rates(parent,genes)
    mrna = [rhs.species.index('m_'+g) for g in genes]
    promoter = [rhs.species.index('ag_'+g) for g in genes]
    production = np.array([rates[g][1] for g in genes])
    losses = np.array([rates[g][2] for g in genes])
    fast_index,slow_index = rhs.species.index(ACTIVITY),rhs.species.index(DRIVER)
    trace = []
    for iteration in range(40):
        for g in genes:
            if g != 'CDH1':
                rhs.roadrunner[gain_id(g)] = slow[g]
                rhs.roadrunner['flat_transient_gain_'+g] = fast[g]
        prep = preincubate(rhs,48*3600,rtol=1e-9,atol=1e-14,sample_seconds=(18*3600,))
        ends = {}
        for label,minutes,initial,dose in [('early',EARLY,prep.y[:,-1],3.12),
                                           ('late_EGF',[0,1440],prep.y[:,1],1.56),('late_PBS',[0,1440],prep.y[:,1],0.)]:
            sol = solve(rhs,add_ligand_bolus(rhs.species,initial,'E',dose),minutes,1e-9,dense=True)
            ends[label] = []
            for j, minute in enumerate(minutes[1:],1):
                seconds,weights = quadrature_grid(minute)
                states = sol.sol(seconds)
                sustained = states[slow_index]/rhs.roadrunner['dusp6_activity_scale']
                transient = (states[fast_index]-states[slow_index])/rhs.roadrunner['dusp6_activity_scale']
                births = production[:,None]*states[promoter]*np.exp(-losses[:,None]*(minute*60-seconds))*weights
                survived = initial[mrna]*np.exp(-losses*minute*60)
                endpoints = [Endpoint(r,b,sustained,transient) for r,b in zip(survived,births)]
                ends[label].append((endpoints,sol.y[mrna,j]))
        proposals = {}
        errors = []
        for i,g in enumerate(genes):
            late = ends['late_EGF'][0][0][i],ends['late_PBS'][0][0][i]
            actual_late = np.log2(ends['late_EGF'][0][1][i]/ends['late_PBS'][0][1][i])
            early = [(rows[i],prep.y[mrna[i],-1]) for rows,_ in ends['early']]
            actual_early = [np.log2(levels[i]/prep.y[mrna[i],-1]) for _,levels in ends['early']]
            errors.append(abs(log2_at(slow[g],fast[g],*late)-actual_late))
            errors.extend(abs(log2_at(slow[g],fast[g],*endpoint)-a) for endpoint,a in zip(early,actual_early))
            proposals[g] = (0.,0.) if observed[g] is None else conditional_gains(.5*observed[g],late,early_targets[g],early)
        if not np.isfinite(errors).all() or max(errors)>2e-4:
            raise ValueError('Transient survival integrals differ from the coupled full-state solution')
        update = max(max(abs(b-slow[g]),abs(c-fast[g])) for g,(b,c) in proposals.items())
        trace.append(dict(iteration=iteration,max_gain_update=update,max_integral_log2_error=float(max(errors))))
        print(trace[-1],flush=True)
        if update < .002:
            break
        # Relax feedback between promoter fits and the growth signaling states.
        for g,(b,c) in proposals.items():
            slow[g] = .5*(slow[g]+b)
            fast[g] = .5*(fast[g]+c)
    else:
        raise ValueError('Two-timescale fit did not reach the coupled convergence criterion')
    model = apply_flat_promoters(parent,slow,transient=fast)
    return dict(arm=ARM,gains=slow,transient_gains=fast,training_series=['GSE282654','GSE24391'],
                strength=.5,transient_penalty=.01,iterations=trace,sbml_sha256=sha256(model.encode()).hexdigest(),
                input_sha256={**PINS,ZEISEL.name:zeisel_sha},panel_sha256=PANEL_SHA,parent_sha256=PARENT_SHA,
                early_unavailable=[g for g in genes if early_targets[g] is None],
                quarantined={'CDH1':'FZR1/cadherin mismatch'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zeisel-sha',required=True)
    write(RESULTS/(ARM+'_fit.json.gz'),calibration(p.parse_args().zeisel_sha))
