"""Estimate a single EGF-complex SOS activity conditional on the IP3-constrained PLC withdrawal."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite, log
from pathlib import Path
import re

from scipy.optimize import brentq

from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

PLAN=ROOT/'docs/EGF_SOS_EXCHANGE_TRANSFER_PLAN.md'
THESIS='7555a4214ceae661a8122fa7678d66c3ca35f51d2a511e1ea1d5665be7cd730f'
OUTPUT=RESULTS/'egf_sos_exchange_five_arm_forecast.json.gz'
FOS_MIN=[0,15,30,45,60,75,90,120,180,240,300,360]


def bounded_factor(response,target,grid):
    values=[response(x) for x in grid]
    require(min(values)>0 and target>0 and all(isfinite(y) for y in values),'Invalid donor fold')
    for i in range(len(grid)-1):
        if (values[i]-target)*(values[i+1]-target)<=0:
            return brentq(lambda f:response(f)-target,grid[i],grid[i+1],xtol=1e-7),True
    return min(grid,key=lambda f:abs(log(response(f)/target))),False


def exchange_ledger(model):
    import libsbml
    from audit_met_parallel_routes import unique_rate
    formulas={r.getId():libsbml.formulaToL3String(r.getKineticLaw().getMath()) for r in model.getListOfReactions()}
    uses=Counter(p for f in formulas.values() for p in set(re.findall(r'\bk\d+\b',f)))
    rates={}
    for r in model.getListOfReactions():
        left=[p.getSpecies() for p in r.getListOfReactants()]
        if len(left)!=1 or not left[0].startswith('pEE1') or not left[0].endswith('_G2_SOS_RasD'):
            continue
        products={p.getSpecies():p.getStoichiometry() for p in r.getListOfProducts()}
        if 'RasT' not in products:
            continue
        name=r.getId()
        require(products=={left[0].removesuffix('_RasD'):1.,'RasT':1.} and r.getReactant(0).getStoichiometry()==1.,
                'Changed GDP exchange stoichiometry')
        key=unique_rate(formulas[name],left[0],uses)
        rate=model.getParameter(key).getValue()
        require(rate==(1. if 'int_' in left[0] else 10.),'Unexpected native catalytic constant')
        rates[name]=dict(substrate=left[0],parameter=key,rate=rate)
    require(set(rates)=={f'vRP{group}_{j}' for group in (21,24) for j in range(1,9)},
            'Unregistered EGF-GRB2-SOS exchange roster')
    return rates


def forecast(thesis):
    import libsbml
    import numpy as np
    from audit_egfr_ras_input_flux import annotate
    from fit_erk_rna_response import background,solve
    from fit_hgf_signal_availability import trajectory
    from forecast_egf_plc_ip3 import forecast_path
    from forecast_mapk_acute_clock import cycle_rates,reset_cycle
    from simulate_egfr_kinase_block import protein_weights
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    require(sha(thesis)==THESIS,'Unverified unopened thesis')
    clock_file=RESULTS/'mapk_acute_clock_tight.json.gz'
    seal=read_json(RESULTS/'mapk_acute_clock_seal.json')
    require(sha(clock_file)==seal['forecasts'][clock_file.name],'Frozen MAPK option changed')
    clock=read_json(clock_file)
    source_file=RESULTS/'gross_rppa_erk_score.json'
    offset_file=RESULTS/'hgf_availability_gross_transfer.json.gz'
    target=next(r['observed_fold'] for r in read_json(source_file)['timepoints'] if r['hours']==1)
    shift=read_json(offset_file)['common_signal_offset_nmol']
    base,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    ref=read_json(forecast_path('native'))
    signature=sha256(base.encode()).hexdigest()
    require(signature==ref['parent_sha256']==clock['sbml_sha256'],'Different full-cell source')
    document=libsbml.readSBMLFromString(base)
    model=document.getModel()
    rates=exchange_ledger(model)
    plc=ref['reactions']
    mapk=cycle_rates(model)
    require({r['parameter'] for r in rates.values()}.isdisjoint(p[0] for p in mapk.values()),'SOS clock parameter overlap')
    rhs=ConcentrationRHS(base,{s:0. for s in LIGANDS})
    ras_weights,routes,_=annotate(model,rhs)
    erk=protein_weights(model,rhs.species)[0]['ppERK']
    genes=[*read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'],'MYC','DUSP6']
    f_idx=rhs.species.index('m_FOS')
    rna_indices=[rhs.species.index('m_'+g) for g in genes]
    ip_idx=rhs.species.index('IP3')
    ins_idx=rhs.species.index('INS')
    tol=1e-9
    initial={}
    def prep(plc_fraction,sos_factor,clock_factor,h,ins):
        for p in plc.values():
            rhs.roadrunner[p['parameter']]=plc_fraction
        for p in rates.values():
            rhs.roadrunner[p['parameter']]=p['rate']*sos_factor
        reset_cycle(rhs.roadrunner,mapk,clock_factor)
        key=(plc_fraction,sos_factor,clock_factor,h,ins)
        if key not in initial:
            start=rhs.initial_state.copy()
            start[ins_idx]=ins
            initial[key]=solve(rhs,start,[0,h*60],tol).y[:,-1]
        return initial[key]
    grid={}
    def donor(factor):
        if factor not in grid:
            prepared=prep(0.,factor,1.,18,0.)
            concentrations=[float(erk@trajectory(rhs,prepared,'E',d,[0,60],tol)[:,-1]) for d in (0.,1.56)]
            grid[factor]=dict(nmol=concentrations,fold=(concentrations[1]+shift)/(concentrations[0]+shift))
        return grid[factor]['fold']
    fitted,attained=bounded_factor(donor,target,[1.,2.,4.,8.,16.,64.])
    require(not attained or abs(donor(fitted)-target)<1e-5,'SOS donor solve failed')
    conditions={'native':(1.,1.,1.),'mapk_clock':(1.,1.,clock['fitted_factor']),'plc_off':(0.,1.,1.),
                'sos':(0.,fitted,1.),'sos_mapk_clock':(0.,fitted,clock['fitted_factor'])}
    outcomes={}
    for label,(p,s,c) in conditions.items():
        outcomes[label]={}
        for cohort,h,ins,dose,minutes in [('Gross',18,0.,1.56,[0,5,10,60,240,480,1440,2880]),
            ('IP3',23,0.,1.56,[0,.5,1,15]),('Manchester_insulin',48,1722.,3.12,FOS_MIN),
            ('Manchester_without_insulin',48,0.,3.12,FOS_MIN)]:
            prepared=prep(p,s,c,h,ins)
            t=trajectory(rhs,prepared,'E',dose,minutes,tol)
            v=trajectory(rhs,prepared,'E',0.,minutes,tol)
            require(min(t[f_idx])>0 and np.all(v[rna_indices]>0) and min(v[ip_idx])>0,'Nonphysical assay stock')
            markers=dict(FOS_log2_own_T0=np.log2(t[f_idx]/t[f_idx][0]).tolist(),pERK_nmol=(erk@t).tolist(),
                         vehicle_pERK_nmol=(erk@v).tolist(),RasGTP_nmol=(ras_weights['RasT']@t).tolist(),
                         vehicle_RasGTP_nmol=(ras_weights['RasT']@v).tolist(),
                         IP3_folds=(t[ip_idx]/v[ip_idx]).tolist(),residual_insulin_nM=t[ins_idx].tolist())
            if cohort=='Gross':
                markers['rna_log2_vs_vehicle']=dict(zip(genes,np.log2(t[rna_indices]/v[rna_indices]).tolist()))
                flux={}
                for i,m in enumerate(minutes[:4]):
                    rhs(m*60,t[:,i]); all_flux=rhs.roadrunner.model.getReactionRates()
                    contributions={k:float(sum(all_flux[idx] for name,idx in pairs)) for k,pairs in routes.items()}
                    contributions['registered_EGF_SOS']=float(sum(all_flux[idx] for pairs in routes.values()
                                                     for name,idx in pairs if name in rates))
                    flux[str(m)]=contributions
                markers['Ras_exchange_nmol_s']=flux
            outcomes[label][cohort]=dict(minutes=minutes,**markers)
    return dict(parent_sha256=signature,experimental_rate_constants=rates,PLC_reactions=plc,donor_target=target,
                offset_nmol=shift,donor_trials=grid,fitted_factor=fitted,bracketed=attained,arm_settings=conditions,
                MAPK_original_bracket=clock['bracketed'],arms=outcomes,source_sha256={p.name:sha(p) for p in
                [PLAN,Path(__file__),source_file,offset_file,clock_file,forecast_path('native'),thesis]})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('thesis',type=Path)
    args=parser.parse_args()
    save(OUTPUT,forecast(args.thesis))
    print(sha(OUTPUT))
