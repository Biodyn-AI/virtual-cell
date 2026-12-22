"""Replay the signed Ram fixations with nuclear Fos/Jun stoichiometry and adaptive MYC feedback."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from forecast_ram_nuclear_myc import ROOT,timing
from score_ram_nuclear_myc import forecast_key

ADAPTIVE='a57faaca86899d4749aa25765e98e6acd88cdc1a0bf5bd4ce254ae93d8bb1cb4'
FIT='c7cf0fb17bf82c7aeb0516c491e04b2b8af255dc557ff06137dbe6014a00bdc6'
PLAN=ROOT/'docs/RAM_FOUR_PROTEIN_AND_ADAPTIVE_MYC_PLAN.md'
ORIGINAL='86a8554eeca4146625873a4130fdc10a6a846e210229c5ae3d00a21a795a7509'
EXPECTED={'cFos':{'cFos':1,'pcFos':1,'pcFos_cJun':1,'cFos_pRSKnuc':1,'cFos_ppERKnuc':1},
          'cJun':{'cJun':1,'pcFos_cJun':1}}


def select_nuclear_pools(rows,compartments):
    pools={'cFos':{},'cJun':{}}
    for r in rows:
        species=r['']
        if compartments.get(species)=='Nucleus':
            for group,observable in [('cFos','Fos'),('cJun','Jun')]:
                amount=float(r[observable])
                if amount<0:
                    raise ValueError('Invalid source stoichiometry')
                if amount:
                    pools[group][species]=amount
    if not all(pools.values()):
        raise ValueError('Incomplete nuclear moieties')
    return pools


def forecast(arm,tight):
    import libsbml
    from fit_erk_rna_response import background,solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_myc_adaptive_batch import adaptive_cell
    from score_flat90_transfer import RESULTS,read_json,require,sha
    from simulate_egfr_kinase_block import OBS
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    lock=RESULTS/'ram_nuclear_forecast_seal.json'
    require(sha(lock)==ORIGINAL,'Ram enrollment changed')
    prior=RESULTS/('ram_nuclear_parent'+('_tight' if tight else '')+'.json.gz')
    require(sha(prior)==read_json(lock)['sources'][prior.name],'Previous Ram forecast changed')
    original=read_json(prior)
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(xml.encode()).hexdigest()==original['xml_sha256'],'Different native parent model')
    if arm=='adaptive':
        fit=RESULTS/'myc_response_memory_ljp006_fit.json.gz'
        require(sha(fit)==FIT,'Different adaptive donor')
        xml=adaptive_cell(xml,read_json(fit))
        require(sha256(xml.encode()).hexdigest()==ADAPTIVE,'Different adaptive equations')
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    rhs=ConcentrationRHS(xml,{n:{'E':20/6.2,'INS':1722.}.get(n,0.) for n in LIGANDS})
    comp={sp:model.getSpecies(sp).getCompartment() for sp in rhs.species}
    with OBS.open() as f:
        pools=select_nuclear_pools(csv.DictReader(f,delimiter='\t'),comp)
    require(pools==EXPECTED and comp['cMyc']==comp['ppERKnuc']=='Nucleus','Native nuclear antibody moiety changed')
    indices={g:[(rhs.species.index(sp),c) for sp,c in ids.items()] for g,ids in pools.items()}
    for g in ('cMyc','ppERKnuc','m_MYC'):
        indices[g]=[(rhs.species.index(g),1.)]
    targets=kinase_targets(model)['MEK']
    def set_activity(level):
        for parameter,k in targets.values():
            rhs.roadrunner[parameter]=k*level
    tol=original['tolerance']
    grouped=defaultdict(list)
    for r in original['predictions']:
        grouped[(r['clock'],r['ng_ml'],r['egf_hours'])].append(r)
    wash=solve(rhs,rhs.initial_state,[0,960],tol).y[:,-1].copy()
    for name in LIGANDS:
        wash[rhs.species.index(name)]=0.
    prep_times=[0,*sorted({timing(ex,0,clock)[0] for clock,ng,ex in grouped}|{1200})]
    preps=dict(zip(prep_times,solve(rhs,wash,prep_times,tol).y.T))
    rows=[]
    error=0.
    for (clock,dose,exposure),schedules in grouped.items():
        set_activity(1.)
        pre,full,_=timing(exposure,0,clock)
        clocks=sorted({0,full,*[full-60*r['pd_hours'] for r in schedules]})
        start=add_ligand_bolus(rhs.species,preps[pre],'E',dose/6.2)
        baseline=dict(zip(clocks,solve(rhs,start,clocks,tol).y.T))
        for r in schedules:
            length=60*r['pd_hours']
            if length:
                set_activity(r['residual'])
                state=solve(rhs,baseline[full-length],[0,length],tol).y[:,-1]
            else:
                state=baseline[full]
            amount={g:float(sum(c*state[pos] for pos,c in v)) for g,v in indices.items()}
            if arm=='parent':
                error=max(error,max(abs(amount[g]-r['nM'][g]) for g in r['nM']))
            require(min(amount[g] for g in ('cFos','cJun','cMyc','m_MYC'))>0 and amount['ppERKnuc']>=-1e-12,'Invalid endpoint')
            rows.append({**r,'nM':amount})
    require(len(rows)==126 and len({forecast_key(r) for r in rows})==126,'Incomplete schedule replay')
    require(error<1e-8,'Existing native MYC/ERK trajectory differs')
    return dict(arm=arm,tight=tight,nuclear_moieties=pools,model_sha256=sha256(xml.encode()).hexdigest(),source_model_lock=ORIGINAL,
                observer_table_sha256=sha(OBS),adaptive_donor_sha256=FIT,plan_sha256=sha(PLAN),max_parent_replay_nM=error,predictions=rows)


if __name__=='__main__':
    from score_flat90_transfer import RESULTS,save
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('arm',choices=['parent','adaptive']);cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    save(RESULTS/f'ram_nuclear_panel_{args.arm}{"_tight" if args.tight else ""}.json.gz',forecast(args.arm,args.tight))
