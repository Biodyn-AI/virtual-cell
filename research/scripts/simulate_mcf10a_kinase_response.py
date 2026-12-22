"""Run MEK, AKT or CDK4/6 perturbations through the human RNA model and nine finite protein synthesis costs."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from forecast_benary_single_cell import kinase_targets
from forecast_ccne2_medium_release import cdk_rate
from forecast_myc_adaptive_batch import FIT,adaptive_cell
from forecast_myc_erk_synthesis import edit
from forecast_palbo_synthesis_transfer import INPUT,build
from forecast_ram_protein_panel import FIT as ADAPTIVE_FIT_SHA
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_lincs_prespecified_responses import MYC,MYC_SHA,PALBO,PALBO_SHA
from simulate_egfr_kinase_block import protein_weights,ROSTER
from simulate_mcf10a_gefitinib import funded,restart_ledger,finite
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def exposure_inputs(intervention,levels):
    require(levels and len(set(levels))==len(levels) and np.isfinite(levels).all() and min(levels)>=0,'Invalid or duplicate exposure')
    require(intervention in ('palbociclib','MEK','MK-2206'),'Unknown intervention')
    if intervention=='MK-2206':
        from forecast_cdkn1b_akt import DRUG_FIT
        require(sha(DRUG_FIT)=='61f5000b19c3cabc07ebfc736a54ed489734ce8ca5c89c530a441398261f2baa','Changed AKT inhibition donor')
        accessible=read_json(DRUG_FIT)['estimates']['released']['accessible_nM']
        return [accessible*(dose/10.) for dose in levels]
    if intervention=='MEK':
        require(max(levels)<=1.,'Use a residual kinase activity between zero and one')
        return list(levels)
    return [min(v,1.) for v in levels]


def observed_chain_costs(replicate,references):
    audit=RESULTS/'mcf10a_panel_isoforms.json.gz'
    digest=sha(audit)
    require(digest=='3aa713f9220347bfc0e756493a069aca245a1105a8e0e0e9c6469a53672d84f3' and replicate in (1,2),
            'Select an authenticated MCF10A long-read library')
    label=f'rep{replicate}ENCSR813UIT'
    genes=read_json(audit)['genes']
    selected={};support={}
    for gene,ref in references.items():
        row=genes[gene];lib=row['libraries'][label]
        require(row['funded_reference']['sequence_sha256']==ref['sequence_sha256'] and lib['resolved_reads']>0,
                'Reference or transcript support mismatch')
        selected[gene]=lib['conditional_cost']
        support[gene]=dict(resolved_reads=lib['resolved_reads'],total_reads=lib['reads'])
    return selected,dict(source_sha256=digest,library=label,support=support,
                         assumption='Equal initiation per resolved transcript; mixture fixed through conditioning and intervention')


def mek_profile(parent,strength):
    if strength=='adaptive':
        require(sha(FIT)==ADAPTIVE_FIT_SHA,'Adaptive MYC donor fit changed')
        return adaptive_cell(parent,read_json(FIT)),finite.KINASE_RESPONSE_MODELS['MYC-ERK adaptive']
    require(strength in ('full','half') and sha(MYC)==MYC_SHA,'Invalid MYC-ERK model')
    calibration=read_json(MYC)['variants'][strength]
    return edit(parent,calibration['pivot_nM'],calibration['weight']),calibration['sbml_sha256']


def mk2206_profile(parent,strength):
    from forecast_cdkn1b_akt import GENE_FIT,model_xml
    require(strength in ('native','foxo-cdkn1b') and
            sha(GENE_FIT)=='f045c9e21ccec6e81507be209adb328ced4381d92600d0fb2e2898f75b840eaf','Invalid AKT-response model')
    fit=read_json(GENE_FIT)
    require(sha256(parent.encode()).hexdigest()==fit['parent_sha256'],'Different CDKN1B parent')
    if strength=='native':
        return parent,fit['parent_sha256']
    return model_xml(fit['weight']),fit['candidate_sha256']


def simulate(intervention,levels,minutes,grade,strength,isoform_library=None):
    inputs=exposure_inputs(intervention,levels)
    require(len(minutes)>=2 and minutes[0]==0 and minutes[-1]<=1440 and np.all(np.diff(minutes)>0),
            'Use increasing times from zero through 24 hours')
    base=background();parent,_=build_research_profile(base,'flat90-pol2',RESULTS)
    if intervention=='MEK':
        xml,enrolled=mek_profile(parent,strength)
        vehicle=1.
    elif intervention=='MK-2206':
        xml,enrolled=mk2206_profile(parent,strength);vehicle=0.
    else:
        require(strength in ('shrunk','full','native') and sha(PALBO)==PALBO_SHA,'Invalid CDK4/6 model')
        xml,_=build(parent,strength)
        enrolled=read_json(PALBO)['numerics'][strength]['sbml_sha256'];vehicle=0.
    require(sha256(xml.encode()).hexdigest()==enrolled,'Signed model did not reproduce')
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,references,lengths,initials=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    costs,isoform_evidence=observed_chain_costs(isoform_library,references) if isoform_library else (None,None)
    reported_costs=costs or {g:ref['per_chain'] for g,ref in references.items()}
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    rhs=ConcentrationRHS(xml,{g:{'E':1.56,'INS':861.}.get(g,0.) for g in LIGANDS})
    genes=[*read_json(ROSTER)['target_ids'],'MYC'];ids=[rhs.species.index('m_'+g) for g in genes]
    weights,_=protein_weights(model,rhs.species)
    rates=kinase_targets(model)['MEK'] if intervention=='MEK' else {}
    rb=cdk_rate(model) if intervention=='palbociclib' else None
    tol=1e-9 if grade=='tight' else 1e-8
    prep=solve(rhs,rhs.initial_state,[0,1440],tol,dense=True)
    prepared,audit=funded(prep,rhs.species,laws,lengths,initials[grade],grade,[0,1440],chain_costs=costs)
    carried=restart_ledger(prepared[:,-1])
    arms={}
    for u in dict.fromkeys([vehicle,*inputs]):
        start=prep.y[:,-1].copy()
        if intervention=='MEK':
            for name,value in rates.values():
                rhs.roadrunner[name]=value*u
        elif intervention=='MK-2206':
            # AKTi is the native free inhibitor pool. Binding and release follow its original reactions.
            start[rhs.species.index('AKTi')]+=u
        else:
            rhs.roadrunner['k320_1']=rb*(1-.9*u)
            if strength!='native':
                rhs.roadrunner[INPUT]=u
        signal=solve(rhs,start,minutes,tol,dense=True)
        stocks,diagnostics=funded(signal,rhs.species,laws,lengths,carried,grade,minutes,chain_costs=costs)
        rna=signal.y[ids]
        protein={g:w@signal.y for g,w in weights.items()}
        require(rna.min()>0 and protein['MYC'].min()>0 and stocks.min()>=0,'Invalid RNA, MYC or nutrient amount')
        if u==vehicle:
            require(all(p.min()>0 for p in protein.values()),'Undefined vehicle protein reference')
            vehicle_rna=rna;vehicle_protein=protein
        folds={g:v/vehicle_protein[g] for g,v in protein.items()}
        minimum=min(v.min() for v in folds.values())
        require(minimum>=-1e-9,'Negative protein response beyond numerical extinction tolerance')
        diagnostics['minimum_unrounded_protein_fold']=float(minimum)
        arms[str(u)]=dict(rna_log2_vs_vehicle=dict(zip(genes,np.log2(rna/vehicle_rna).tolist())),
                          protein_fold_vs_vehicle={g:np.maximum(v,0.).tolist() for g,v in folds.items()},
                          metabolic_states=stocks.T.tolist(),audit=diagnostics,
                          chain_cost_mol={g:{k:(stocks[28+i]*n).tolist() for k,n in reported_costs[g].items()}
                                          for i,g in enumerate(lengths)})
    return dict(intervention=intervention,strength=strength,grade=grade,minutes=list(minutes),medium_nM={'E':1.56,'INS':861.},
                preparation_hours=24,level_to_input=dict(zip(map(str,levels),inputs)),vehicle_input=vehicle,
                state_names=[*finite.NAMES[:28],*[g+'_meter' for g in lengths]],units=['M']*28+['mol']*9,
                prepared_states=prepared[:,-1].tolist(),prepared_audit=audit,arms=arms,sbml_sha256=enrolled,
                ledger_sha256=ledger_sha,script_sha256=sha(Path(__file__)),isoform_evidence=isoform_evidence)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    inputs=cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--mek-residual',type=float,nargs='+',help='Fraction of catalytic activity remaining')
    inputs.add_argument('--palbociclib-um',type=float,nargs='+',help='Nominal extracellular micromolar dose')
    inputs.add_argument('--mk2206-um',type=float,nargs='+',help='Nominal MK-2206 dose. The FOXO-CDKN1B profile transferred at 3 hours and overpredicted at 24 hours.')
    cli.add_argument('--strength',choices=['half','full','shrunk','native','adaptive','foxo-cdkn1b'],
                     help='The adaptive MEK profile was validated for RNA recovery. Its four-hour nuclear MYC protein response failed validation.')
    cli.add_argument('--grade',choices=['standard','tight'],default='standard')
    cli.add_argument('--isoform-library',type=int,choices=[1,2],help='Equal initiation per resolved RNA in one MCF10A long-read library')
    cli.add_argument('--minutes',type=float,nargs='+',default=[0.,180.,1440.]);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    target='MK-2206' if args.mk2206_um else ('MEK' if args.mek_residual else 'palbociclib')
    defaults={'MEK':'full','palbociclib':'shrunk','MK-2206':'native'}
    save(args.output,simulate(target,args.mek_residual or args.palbociclib_um or args.mk2206_um,args.minutes,args.grade,
                              args.strength or defaults[target],args.isoform_library))
