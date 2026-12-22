"""Forecast RNA in EGF-maintained versus 24 h EGF-withdrawn MCF10A cultures."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from fit_erk_rna_response import background
from fit_flat_rna_promoters import development_targets
from native_rna_coverage import RESULTS, write
from predict_egf_glycolysis import scaled
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, BoundedSparseJacobian

EGF_NM = 1.56
INSULIN_NM = 860.


def change_bath(initial, indices, egf):
    state = np.array(initial,dtype=float,copy=True)
    state[indices] = [egf,INSULIN_NM]
    return state


def zero_bath_rates(rates, indices):
    constrained = rates.copy()
    constrained[indices] = 0.
    return constrained


def forecast(profile):
    sbml,ident = build_research_profile(background(),profile,RESULTS)
    rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
    baths = [rhs.species.index(x) for x in ('E','INS')]
    jac = BoundedSparseJacobian(rhs)
    mask = np.ones((len(rhs.species),1))
    mask[baths] = 0.
    def constrained(time, state):
        return zero_bath_rates(rhs(time,state),baths)
    def derivative(time, state):
        return jac(time,state).multiply(mask).tocsc()
    def integrate(initial, hours, rtol, atol):
        seconds = np.array(hours)*3600.
        simulation = solve_ivp(constrained,(0.,seconds[-1]),initial,method='BDF',t_eval=seconds,
                               jac=derivative,rtol=rtol,atol=atol)
        if not simulation.success or not np.array_equal(simulation.t,seconds) or not np.isfinite(simulation.y).all():
            raise ValueError('Unfinished bath protocol '+str(simulation.message))
        if not np.allclose(simulation.y[baths],initial[baths,None],rtol=0,atol=1e-13):
            raise ValueError('Bath concentrations changed during simulation')
        return simulation.y
    initial = change_bath(rhs.initial_state,baths,EGF_NM)
    # Both ages come from the same continuous preparation and use each indicated age's state.
    def both_ages(rtol,atol):
        preparation = integrate(initial,[48,72,96,120],rtol,atol)
        cases = {}
        for index,hours in enumerate((48,96)):
            prepared = preparation[:,2*index]
            withdrawn = integrate(change_bath(prepared,baths,0.),[24],rtol,atol)[:,0]
            cases[hours] = np.column_stack((prepared,preparation[:,2*index+1],withdrawn))
        return cases
    previous = both_ages(1e-9,1e-14)
    latest = both_ages(1e-11,1e-14)
    if any(scaled(np,previous[hours],v,1e-9)>1 for hours,v in latest.items()):
        # Long preparations can amplify small errors in the mitotic oscillation phase.
        previous, latest = latest, both_ages(1e-12,1e-15)
    development = development_targets()
    conditions = {}
    for hours,states in latest.items():
        discrepancy = scaled(np,previous[hours],states,1e-9)
        if discrepancy>1:
            raise ValueError('Full-state bath solve precision failed '+str(discrepancy))
        predictions = {}
        for gene in development:
            _,kept,withdrawn = states[rhs.species.index('m_'+gene)]
            if min(kept,withdrawn)<=0:
                raise ValueError('Nonpositive RNA '+gene)
            predictions[gene] = float(kept/withdrawn)
        conditions[str(hours)] = dict(maintained_over_withdrawn_fold=predictions,
                                      maximum_scaled_error=discrepancy)
    return dict(study='GSE26264',profile=profile,sbml_sha256=ident['sbml_sha256'],primary_preparation_hours=96,
                arm_hours=24,EGF_nM=EGF_NM,insulin_nM=INSULIN_NM,states=len(rhs.species),preparations=conditions,
                development_log2=development,excluded={'CDH1':'cadherin and FZR1 identity conflict'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',choices=('flat90','flat90-full','flat90-transient','mixed-cycle'))
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    write(args.output,forecast(args.profile))
