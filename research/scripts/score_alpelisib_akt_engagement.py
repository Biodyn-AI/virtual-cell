"""Compare the one-hour wild-type MCF10A pAKT HTRF response with the lipid-calibrated model."""
import argparse
from hashlib import sha256
from pathlib import Path

from forecast_accornero_akt import AMBIGUOUS,DUAL,source_ledger
from forecast_alpelisib_class_i import FIT,PARENT,activity_at_dose
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def motif_response(drug,vehicle):
    certain=100*drug['certain']/vehicle['certain']
    all_mono=100*(drug['certain']+drug['mono'])/(vehicle['certain']+vehicle['mono'])
    return dict(certain_percent_DMSO=certain,include_mono_percent_DMSO=all_mono)


def net_lipid_flux(rates,multiplicity,class_i,basal):
    sums=dict(class_I_birth=0.,basal_birth=0.,other_birth=0.,loss=0.)
    for reaction,weight in multiplicity.items():
        flux=weight*rates[reaction]
        if flux<0:
            sums['loss']-=flux
        elif reaction in class_i:
            sums['class_I_birth']+=flux
        elif reaction==basal:
            sums['basal_birth']+=flux
        else:
            sums['other_birth']+=flux
    sums['net']=sums['class_I_birth']+sums['basal_birth']+sums['other_birth']-sums['loss']
    return sums


def block_limit(grade):
    import libsbml
    from fit_erk_rna_response import background,solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import class_i_targets,lipid_multiplicities
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(xml.encode()).hexdigest()==PARENT,'Different block-limit parent')
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    target=class_i_targets(kinase_targets(model)['PI3K']);ledger,_=source_ledger(model)
    rhs=ConcentrationRHS(xml,{s:{'E':1.56,'INS':861.}.get(s,0.) for s in LIGANDS})
    weights=lipid_multiplicities(rhs.species)
    lipid_volumes={s:model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in weights}
    stoich={}
    for rxn in model.getListOfReactions():
        change=sum(x.getStoichiometry()*weights.get(x.getSpecies(),0.) for x in rxn.getListOfProducts())
        change-=sum(x.getStoichiometry()*weights.get(x.getSpecies(),0.) for x in rxn.getListOfReactants())
        if change:
            stoich[rxn.getId()]=change
    require(set(target)|{'vP183'}<=stoich.keys(),'Missing enrolled lipid production')
    rtol=1e-9 if grade=='tight' else 1e-8
    prepared=solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1]
    names=rhs.roadrunner.model.getReactionIds()
    minutes=[0,1,5,15,30,60,180,240];arms={}
    anchor=read_json(FIT)['fraction']
    for residual in (1.,anchor,.2,.1,.05,.01,0.):
        for rate,base in target.values():
            rhs.roadrunner[rate]=base*residual
        states=solve(rhs,prepared.copy(),minutes,rtol).y
        rows=[]
        for minute,state in zip(minutes,states.T):
            rhs(60*minute,state)
            flux=net_lipid_flux(dict(zip(names,rhs.roadrunner.model.getReactionRates())),stoich,set(target),'vP183')
            lipids=sum(weight*state[rhs.species.index(s)]*lipid_volumes[s] for s,weight in weights.items())
            motif={key:sum(state[rhs.species.index(s)]*ledger[s]['volume_liters'] for s in sorted(group))
                   for key,group in [('certain',DUAL),('mono',AMBIGUOUS)]}
            rows.append(dict(PIP3_nmol=lipids,PIP3_free_nM=state[rhs.species.index('PIP3')],S473_nmol=motif,
                FOXOnuc_nM=state[rhs.species.index('FOXOnuc')],CDKN1B_RNA_nM=state[rhs.species.index('m_CDKN1B')],
                PIP3_flux_nmol_s=flux))
        arms[residual]=rows
    return dict(fit_sha256=sha(FIT),parent_sha256=PARENT,minutes=minutes,arms=arms,grade=grade,
                PIP3_net_stoichiometry=stoich)


def compare(grade,figure):
    import libsbml
    from fit_erk_rna_response import background,solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import class_i_targets
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    require(sha(figure)=='6823d68ee148c483d8480e6bf79bdc918547dcbe7f0e176ceb06ccbc6fa86b77','Different HTRF figure')
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    digest=sha256(xml.encode()).hexdigest();require(digest==PARENT,'Different parent equation set')
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    ledger,source=source_ledger(model);rates=class_i_targets(kinase_targets(model)['PI3K'])
    residual=read_json(FIT)['fraction'];tol=1e-9 if grade=='tight' else 1e-8
    scenarios={}
    # Broad dose clocks nearly coincide with four centers in the figure. Visual bands
    # state digitization resolution and line overlap, not sampling or biological error.
    observation_bands={.04:[50,65],.12:[31,45],.37:[14,25],1.11:[4,12]}
    for preparation,scale in [('half',.5),('full',1.)]:
        rhs=ConcentrationRHS(xml,{g:{'E':3.12*scale,'INS':1722*scale}.get(g,0.) for g in LIGANDS})
        prepared=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
        amounts={};response={}
        for dose in [0.,*observation_bands]:
            for rate,base in rates.values():
                rhs.roadrunner[rate]=base*activity_at_dose(dose,residual)
            values=solve(rhs,prepared.copy(),[0,60],tol).y[:,-1]
            amount={s:values[rhs.species.index(s)]*ledger[s]['volume_liters'] for s in DUAL|AMBIGUOUS}
            amounts[dose]={'certain':sum(amount[s] for s in sorted(DUAL)),'mono':sum(amount[s] for s in AMBIGUOUS)}
            response[dose]=motif_response(amounts[dose],amounts[0.])
        scenarios[preparation]=dict(relative=response,amounts_nmol=amounts)
    return dict(scenarios=scenarios,model_sha256=digest,donor_sha256=sha(FIT),grade=grade,ledger=ledger,
        source_registry=source,figure_sha256=sha(figure),published_percent_DMSO_visual_bands=observation_bands,
        dose_identity='approximate threefold dilution from published logarithmic axis, no fit to digitized data',
        study='Scorpion Therapeutics, Horizon Discovery isogenic WT; 1h Ser473 HTRF, complete MEGM + cholera toxin')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('grade',choices=('tight','standard'))
    cli.add_argument('--figure',type=Path);cli.add_argument('--block-limit',action='store_true')
    args=cli.parse_args()
    if args.block_limit:
        save(RESULTS/f'alpelisib_akt_block_limit_{args.grade}.json.gz',block_limit(args.grade))
    else:
        require(args.figure is not None,'Published S473 figure required')
        save(RESULTS/f'alpelisib_akt_engagement_{args.grade}.json.gz',compare(args.grade,args.figure))
