"""Audit MYC production and removal under the published short gefitinib challenge."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OBSERVED_SHA='45bd4dbcd61ede60eb3b5aff33c4bb5ed792deae43e51793ea19b6a6cfb0de5f'
FORECAST_SHA='13f0f5ebee752b177eeea2e1430836ae1f9b60d1df19758334adb06ed7444bd7'


def required_births(minutes,stock_fold,half_life_min):
    """Survival-weighted mean births on each interval in units of k times starting stock."""
    t,p=np.asarray(minutes,dtype=float),np.asarray(stock_fold,dtype=float)
    if (t.ndim!=1 or t.shape!=p.shape or len(t)<2 or t[0]!=0 or p[0]!=1 or
            not np.isfinite([*t,*p,half_life_min]).all() or half_life_min<=0 or min(np.diff(t))<=0 or min(p)<0):
        raise ValueError('Expected an increasing clock, own starting stock and finite positive half-life')
    exponent=-np.log(2)*np.diff(t)/half_life_min
    return (p[1:]-np.exp(exponent)*p[:-1])/(-np.expm1(exponent))


def audit(scenario):
    from forecast_myc_late_balance import protein_from_births
    from simulate_egfr_kinase_block import audited_constants,adjusted_rates,background,build_research_profile,LIGANDS,solve
    from simulate_myc_protein_kinetics import AVOGADRO,CYTOPLASM_L,NUCLEUS_L
    from vhcell.myc_protein_kinetics import apply_myc_protein_kinetics_sbml
    from vhcell.signaling_sparse import ConcentrationRHS
    import libsbml

    folder=ROOT/'results'
    source=(folder/'egfr_kinase_block_gse23135_forecast.json.gz').read_bytes()
    observed_source=(folder/'kappler_gefitinib_protein_observations.json').read_bytes()
    if sha256(source).hexdigest()!=FORECAST_SHA or sha256(observed_source).hexdigest()!=OBSERVED_SHA:
        raise ValueError('Changed reference forecast or MYC readback')
    forecast=json.loads(gzip.decompress(source))['runs'][f'forecast-24-{scenario}-1e-08.json.gz']
    obs=json.loads(observed_source)
    minutes=obs['minutes']
    measured=obs['series']['MYC']
    model_text,_=build_research_profile(background(),'flat90-pol2',folder)
    xml=apply_myc_protein_kinetics_sbml(model_text,scenario)
    if sha256(xml.encode()).hexdigest()!=forecast['model_sha256']:
        raise ValueError('Expected the frozen 24-hour model')
    document=libsbml.readSBMLFromString(xml)
    rates,_,_=audited_constants(document.getModel())
    rhs=ConcentrationRHS(xml,{k:forecast['medium_nM'][k] for k in LIGANDS})
    rr=rhs.roadrunner
    myc,rna,eif4e=[rhs.species.index(k) for k in ('cMyc','m_MYC','EIF4E')]
    prepared=solve(rhs,rhs.initial_state,[0,24*60],1e-8).y[:,-1]
    unit=CYTOPLASM_L*1e-9*AVOGADRO
    start=prepared[myc]*NUCLEUS_L*1e-9*AVOGADRO
    k=rr['k226']*CYTOPLASM_L/NUCLEUS_L
    half_life=np.log(2)/k/60
    rate,km=rr['k102_1'],rr['k102_2']
    def birth(state):
        return rate*state[rna]*state[eif4e]/(km+state[eif4e])*unit
    report=dict(scenario=scenario,model_sha256=forecast['model_sha256'],forecast_sha256=FORECAST_SHA,
                observed_sha256=OBSERVED_SHA,minutes=minutes,starting_copies=start,removal_per_s=k,
                modeled_half_life_min=half_life,starting_birth_copies_per_s=birth(prepared),arms={})
    for arm in (['untreated','partial','complete'] if scenario=='current' else ['untreated','partial']):
        registered=forecast['arms'][arm]
        for key,value in adjusted_rates(rates,registered['affected'],registered['retention']).items():
            rr[key]=value
        solution=solve(rhs,prepared.copy(),minutes,1e-8,dense=True)
        rows=[]
        for t,state in zip(solution.t,solution.y.T):
            rhs(t,state)
            copies=state[myc]*NUCLEUS_L*1e-9*AVOGADRO
            new=birth(state)
            reconstructed=protein_from_births(start,lambda s:birth(solution.sol(s)),t,k)
            np.testing.assert_allclose([new,k*copies,reconstructed],
                [rr['vTL100']*1e-9*AVOGADRO,rr['vTLCd83']*1e-9*AVOGADRO,copies],rtol=1e-6)
            rows.append(dict(protein_fold=copies/start,mature_rna_fold=state[rna]/prepared[rna],
                    free_eif4e_nM=state[eif4e],eif4e_saturation_fold=(state[eif4e]/(km+state[eif4e]))/(prepared[eif4e]/(km+prepared[eif4e])),
                    birth_copies_per_s=new,removal_copies_per_s=k*copies,transcription_copies_per_s=rr['vTC100']*1e-9*AVOGADRO,
                    translation_relative_to_start=new/birth(prepared),initial_pool_survival=np.exp(-k*t),
                    reconstruction_relative_error=reconstructed/copies-1))
        simulated=[r['protein_fold'] for r in rows]
        indices=[forecast['minutes'].index(m) for m in minutes]
        np.testing.assert_allclose(simulated,np.array(registered['protein_folds']['MYC'])[indices],rtol=1e-6)
        report['arms'][arm]=dict(by_clock=rows,mean_interval_birth_in_start_loss_units=required_births(minutes,simulated,half_life).tolist())
    # Given a fixed clearance, the protein trajectory determines the mean required
    # production in each interval even if its instantaneous rate varies.
    report['measured_conditional_interval_birth_in_start_loss_units']=required_births(minutes,measured['own_T0_fold'],half_life).tolist()
    ranges=np.array(measured['visible_ordinate_fold_range'])
    survival=np.exp(-k*60*np.diff(minutes))
    report['conditional_visible_marker_envelope']=np.column_stack(((ranges[1:,0]-survival*ranges[:-1,1])/(1-survival),
            (ranges[1:,1]-survival*ranges[:-1,0])/(1-survival))).tolist()
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scenario',choices=['current','turnover_balanced'])
    args=cli.parse_args()
    output=ROOT/'results'/f'kappler_myc_balance_{args.scenario}.json'
    payload=json.dumps(audit(args.scenario),allow_nan=False,indent=2,sort_keys=True)+'\n'
    if output.exists() and output.read_text()!=payload:
        raise ValueError('A different MYC balance is already saved')
    output.write_text(payload)
