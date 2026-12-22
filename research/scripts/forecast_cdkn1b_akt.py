"""Calibrate accessible MK-2206 and a bounded CDKN1B promoter before opening independent RNA wells."""
import argparse
from hashlib import sha256
from math import isfinite,log2,log10
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

from forecast_alpelisib_class_i import FIT,PARENT,activity_at_dose,washed_state
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

PLAN=ROOT/'docs/CDKN1B_AKT_INHIBITION_TRANSFER_PLAN.md'
REFERENCE=1.39884393291265
WT_AKT='fffaa4d5d0cea1ae5d20fdb67f8a43ee9942d9a9f122b9aef6ddd1c629419933'
WT_FOXO='c4656ea76af064e48936dfd55dc4a20f4aff20cd2c8bf6c4583f4d3467c28519'
CLOCKS=[0,15,30,60,90,120,180,240]
DOSES=(.04,.12,.37,1.11,3.33,10.)
DRUG_FIT=RESULTS/'cdkn1b_mk2206_signaling_fit.json.gz'
GENE_FIT=RESULTS/'cdkn1b_foxo_response_fit.json.gz'


def promoter_multiplier(concentration,reference,gain):
    require(reference>0 and 0<=gain<=1 and isfinite(concentration),'Invalid CDKN1B promoter input')
    relative=(max(0.,concentration)/reference)**4
    return 1-gain+gain*2*relative/(1+relative)


def excess_area(minutes,stimulated,control):
    require(len(minutes)==len(stimulated)==len(control) and all(t2>t1 for t1,t2 in zip(minutes,minutes[1:])),
            'Invalid physical AUC times')
    difference=[s-c for s,c in zip(stimulated,control)]
    return sum((t2-t1)*(a+b)*.5 for t1,t2,a,b in zip(minutes,minutes[1:],difference,difference[1:]))


def model_xml(weight=None):
    import libsbml
    from fit_erk_rna_response import background
    from vhcell.erk_rna_response import transcription_map
    from vhcell.rna_regulation_profiles import build_research_profile
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(parent.encode()).hexdigest()==PARENT,'Parent has changed')
    if weight is None:
        return parent
    promoter_multiplier(REFERENCE,REFERENCE,weight)
    doc=libsbml.readSBMLFromString(parent);model=doc.getModel()
    rxn=model.getReaction(transcription_map(ET.fromstring(parent),{'CDKN1B'})['CDKN1B'][0])
    require(rxn.getNumProducts()==1 and rxn.getProduct(0).getSpecies()=='m_CDKN1B','Unexpected CDKN1B source')
    law=rxn.getKineticLaw();native=libsbml.formulaToL3String(law.getMath())
    gain=model.createParameter();gain.setId('CDKN1B_acute_FOXO_weight');gain.setConstant(True)
    gain.setUnits('dimensionless');gain.setValue(weight)
    p=f'pow(piecewise(FOXOnuc,FOXOnuc>0,0)/{REFERENCE},4)'
    mult=f'(1-CDKN1B_acute_FOXO_weight+2*CDKN1B_acute_FOXO_weight*({p})/(1+({p})))'
    require(law.setMath(libsbml.parseL3Formula(f'({native})*{mult}'))==libsbml.LIBSBML_OPERATION_SUCCESS,
            'Invalid CDKN1B transcription multiplier')
    return libsbml.writeSBMLToString(doc)


def growth(xml,scale):
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    return ConcentrationRHS(xml,{g:{'E':3.12*scale,'INS':1722.*scale}.get(g,0.) for g in LIGANDS})


def author_quantities(directory):
    import numpy as np
    from scipy.io import loadmat
    quantities={};counts={};identities={}
    for assay,expected in [('pAKT',WT_AKT),('FOXO3a',WT_FOXO)]:
        path=directory/f'MCF10A_{assay}.mat';require(sha(path)==expected,'Changed parental single-cell matrix')
        array=loadmat(path)['single_'+assay]
        require(array.shape==(8,8,4),'Unexpected paired time/ligand/inhibitor axes')
        quantities[assay]={};counts[assay]={};identities[path.name]=expected
        for ligand,column in [('IGF1',1),('NS',7),('EGF',0)]:
            for arm,arm_id in [('vehicle',0),('MK2206',1)]:
                key=ligand+'_'+arm;values=[];sizes=[]
                for i in range(8):
                    cells=array[i,column,arm_id][:,0];finite=cells[np.isfinite(cells)]
                    require(len(finite)>0,'Empty physical condition')
                    values.append(float(median(finite)));sizes.append([len(cells),len(finite)])
                quantities[assay][key]=values;counts[assay][key]=sizes
    ratios={}
    for scale in ('released','base10_sensitivity'):
        signals={k:[v if scale=='released' else 10**v for v in series] for k,series in quantities['pAKT'].items()}
        areas={arm:excess_area(CLOCKS[:4],signals['IGF1_'+arm][:4],signals['NS_'+arm][:4]) for arm in ('vehicle','MK2206')}
        own={arm:excess_area(CLOCKS[:4],signals['IGF1_'+arm][:4],[signals['IGF1_'+arm][0]]*4) for arm in areas}
        require(areas['vehicle']>areas['MK2206']>0.,'No positive observed drug-sensitive IGF1 excess')
        ratios[scale]=dict(areas=areas,remaining=areas['MK2206']/areas['vehicle'],
                           own_zero_areas=own,own_zero_remaining=own['MK2206']/own['vehicle'])
    return dict(medians=quantities,counts_all_and_finite=counts,IGF1_excess=ratios,sha256=identities)


def calibrate_drug(directory):
    import libsbml
    from scipy.optimize import brentq
    from fit_erk_rna_response import solve
    from forecast_accornero_akt import DUAL,source_ledger
    raw=author_quantities(directory);xml=model_xml();rhs=growth(xml,1.)
    doc=libsbml.readSBMLFromString(xml);ledger,_=source_ledger(doc.getModel())
    prepared=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
    washed=washed_state(rhs.species,prepared)
    starved=solve(rhs,washed,[0,300],1e-8).y[:,-1]
    fresh=washed_state(rhs.species,starved);cache={}
    def simulate(concentration):
        if concentration in cache:
            return cache[concentration]
        exposure=fresh.copy();exposure[rhs.species.index('AKTi')]+=concentration
        pre=solve(rhs,exposure,[0,60],1e-8).y[:,-1]
        outputs={}
        for ligand,dose in [('IGF1',100/7.649),('NS',0.)]:
            current=pre.copy();current[rhs.species.index('I')]+=dose
            states=solve(rhs,current,CLOCKS,1e-8).y
            akt=sum(states[rhs.species.index(s)]*ledger[s]['volume_liters'] for s in sorted(DUAL))
            cyt=sum(states[rhs.species.index(s)] for s in ('FOXO','pFOXO','FOXO_ppAKT'))
            cn=cyt/states[rhs.species.index('FOXOnuc')]
            require(min(cn)>0,'Negative nuclear or cytoplasmic FOXO')
            outputs[ligand]=dict(S473_nmol=akt.tolist(),FOXO_log10_CN=[log10(x) for x in cn])
        area=excess_area(CLOCKS[:4],outputs['IGF1']['S473_nmol'][:4],outputs['NS']['S473_nmol'][:4])
        cache[concentration]=dict(area=area,outputs=outputs)
        return cache[concentration]
    vehicle=simulate(0.)['area'];require(vehicle>0.,'No native vehicle IGF1 excess')
    ratio=lambda n:simulate(n)['area']/vehicle
    estimates={}
    for scale,v in raw['IGF1_excess'].items():
        observed=v['remaining'];lo,hi=ratio(0.),ratio(10000.)
        require(hi<=observed<=lo,'Drug availability cannot represent physical IGF1 excess')
        dose=brentq(lambda n:ratio(n)-observed,0.,10000.,xtol=1e-4)
        estimates[scale]=dict(accessible_nM=dose,ratio=ratio(dose),forecast=simulate(dose))
    return dict(observed=raw,estimates=estimates,vehicle=simulate(0.),nominal=simulate(10000.),
                model_sha256=PARENT,minutes=CLOCKS,plan_sha256=sha(PLAN),effective_fit_scale='released',
                numerical_bracket={n:v['area']/vehicle for n,v in cache.items()})


def alpelisib_response(rhs,rates,scale,dose,minutes,washed,tol,conditioned=None):
    from fit_erk_rna_response import solve
    require(abs(rhs.initial_state[rhs.species.index('E')]-3.12*scale)<1e-8,'Wrong preparation scale')
    for rate,base in rates.values():
        rhs.roadrunner[rate]=base
    gene=rhs.species.index('m_CDKN1B')
    if conditioned is None:
        prepared=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
        if washed:
            prepared=washed_state(rhs.species,prepared)
        vehicle=solve(rhs,prepared.copy(),minutes,tol).y[gene]
    else:
        require(not washed and len(conditioned[1])==len(minutes),'Wrong shared growing vehicle protocol')
        prepared,vehicle=conditioned
    fraction=activity_at_dose(dose,read_json(FIT)['fraction'])
    for rate,base in rates.values():
        rhs.roadrunner[rate]=base*fraction
    drug=solve(rhs,prepared.copy(),minutes,tol).y[gene]
    return dict(log2=[log2(a/b) for a,b in zip(drug,vehicle)],vehicle_nM=vehicle.tolist())


def target_rates(xml):
    import libsbml
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import class_i_targets
    doc=libsbml.readSBMLFromString(xml)
    return class_i_targets(kinase_targets(doc.getModel())['PI3K'])


def calibrate_gene():
    from scipy.optimize import brentq
    xml=model_xml(0.);rhs=growth(xml,.5);target=target_rates(xml)
    source=RESULTS/'alpelisib_broad_held_score.json.gz'
    require(sha(source)=='ee241f8bc450e9cfcee051eb986382af8ddedcb485635976a782480fc765be68','Changed RNA donor')
    observed=read_json(source)['observed']['alpelisib']['CDKN1B']['3:1.11']
    trials={}
    def outcome(gain):
        if gain not in trials:
            rhs.roadrunner['CDKN1B_acute_FOXO_weight']=gain
            trials[gain]=alpelisib_response(rhs,target,.5,1.11,[0,180],False,1e-8)
        return trials[gain]['log2'][-1]
    lower,upper=outcome(0.),outcome(1.)
    require(upper>lower,'Nonincreasing promoter transfer')
    if lower<=observed<=upper:
        gain=brentq(lambda w:outcome(w)-observed,0,1,xtol=1e-6)
    else:
        gain=0. if observed<lower else 1.
    return dict(weight=gain,observed=observed,predicted=outcome(gain),reachable=[lower,upper],trials=trials,
                parent_sha256=PARENT,candidate_sha256=sha256(model_xml(gain).encode()).hexdigest(),
                plan_sha256=sha(PLAN),alpelisib_score_sha256=sha(source))


def recipient(variant,grade):
    from fit_erk_rna_response import solve
    fit=read_json(GENE_FIT);drug=read_json(DRUG_FIT)
    xml=model_xml(fit['weight'] if variant=='candidate' else None);digest=sha256(xml.encode()).hexdigest()
    require(digest==(fit['candidate_sha256'] if variant=='candidate' else PARENT),'Changed recipient XML')
    rhs=growth(xml,.5);tol=1e-9 if grade=='tight' else 1e-8
    prep=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1];r=rhs.species.index('m_CDKN1B');minutes=[0,180,1440]
    baseline=solve(rhs,prep.copy(),minutes,tol).y[r]
    exposures={'calibrated':drug['estimates']['released']['accessible_nM'],
               'base10_sensitivity':drug['estimates']['base10_sensitivity']['accessible_nM'],'nominal':10000.}
    forecasts={}
    for label,ten_uM in exposures.items():
        scores={}
        for dose in DOSES:
            state=prep.copy();state[rhs.species.index('AKTi')]+=ten_uM*dose/10.
            value=solve(rhs,state,minutes,tol).y[r];scores[dose]=[log2(x/y) for x,y in zip(value,baseline)]
        forecasts[label]=scores
    historical={}
    # These are diagnostic replays from the discovery assays. Fresh MK-2206 wells remain held.
    rates=target_rates(xml)
    for dose in DOSES:
        historical['Broad_'+str(dose)]=alpelisib_response(rhs,rates,.5,dose,minutes,False,tol,(prep,baseline))
    half=growth(xml,1.)
    historical['MSK_1uM']=alpelisib_response(half,rates,1.,1.,[0,240],True,tol)
    return dict(variant=variant,grade=grade,model_sha256=digest,minutes=minutes,forecasts=forecasts,
                historical=historical,drug_sha256=sha(DRUG_FIT),gene_sha256=sha(GENE_FIT),plan_sha256=sha(PLAN))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('drug','gene','recipient'));cli.add_argument('--directory',type=Path)
    cli.add_argument('--variant',choices=('native','candidate'),default='native')
    cli.add_argument('--grade',choices=('standard','tight'),default='tight')
    args=cli.parse_args()
    if args.action=='drug':
        save(DRUG_FIT,calibrate_drug(args.directory))
    elif args.action=='gene':
        save(GENE_FIT,calibrate_gene())
    else:
        save(RESULTS/f'cdkn1b_mk2206_{args.variant}_{args.grade}.json.gz',recipient(args.variant,args.grade))
