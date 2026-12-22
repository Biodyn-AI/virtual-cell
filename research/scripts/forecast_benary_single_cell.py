"""Freeze RNA responses to EGF and to later MEK or lipid kinase inhibition in MCF10A."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from forecast_ccne2_medium_release import alter_promoter
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/BENARY_SINGLE_CELL_RNA_PROTOCOL.md'


def kinase_targets(model):
    defined={'MEK':{},'PI3K':{}}
    explicit={'vP35':('ERK_ppMEK',{'ppMEK','pERK'}),'vP38':('pERK_ppMEK',{'ppMEK','ppERK'}),
              'vP183':('PIP2',{'PIP3'})}
    for r in model.getListOfReactions():
        name=r.getId()
        products={s.getSpecies() for s in r.getListOfProducts()}
        if name in explicit:
            source,wanted=explicit[name]
        elif re.fullmatch(r'vRP(30|33)_\d+',name):
            source=r.getReactant(0).getSpecies()
            klass,lipid,changed=('PI3K1','PIP2','PIP3') if name.startswith('vRP30') else ('PI3K2','PIP','PI3P')
            require(source.endswith('_'+klass+'_'+lipid),'Lipid kinase complex identity changed')
            wanted={source.rsplit('_',1)[0],changed}
        else:
            continue
        formula=libsbml.formulaToL3String(r.getKineticLaw().getMath())
        coefficient=re.fullmatch(r'(k\d+) \* '+source+r' \* Cytoplasm',formula)
        require(coefficient and r.getNumReactants()==1 and r.getReactant(0).getSpecies()==source
                and products==wanted,'Wrong kinase reaction '+name)
        rate=coefficient[1]
        value=model.getParameter(rate).getValue()
        if name=='vP183':
            basal={name:(rate,value)}
        else:
            defined['MEK' if name in explicit else 'PI3K'][name]=(rate,value)
    defined['PI3K_basal']={**defined['PI3K'],**basal}
    require(len(defined['PI3K'])==58 and len(defined['MEK'])==2
            and len({k for k,v in [*defined['PI3K_basal'].values(),*defined['MEK'].values()]})==61,'Invalid kinase set')
    return defined


def simulate(variant,tight):
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml=alter_promoter(xml,variant)
    doc=libsbml.readSBMLFromString(xml)
    parameters=kinase_targets(doc.getModel())
    rhs=ConcentrationRHS(xml,{g:0. for g in LIGANDS})
    genes=[*read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'],'MYC']
    identities={**{g:'m_'+g for g in genes},**{s:s for s in ['ppERK','ppMEK','PIP3','PI3P','cMyc']}}
    indices=[rhs.species.index(s) for s in identities.values()]
    rtol=1e-9 if tight else 1e-7
    prep=solve(rhs,rhs.initial_state,[0,2880],rtol).y[:,-1]
    response=solve(rhs,add_ligand_bolus(rhs.species,prep,'E',1.17),[0,900],rtol).y[:,-1]
    def read(states):
        amounts=states[indices]
        require(np.isfinite(amounts).all() and amounts[:len(genes)].min()>0 and amounts.min()>=-1e-12,
                'Benary forecast has an invalid amount')
        return dict(zip(identities,amounts.tolist()))
    arms={}
    reset=dict([*parameters['MEK'].values(),*parameters['PI3K_basal'].values()])
    for target,fraction in [('EGF',1.),('MEK',.1),('MEK',0.),('PI3K',.1),('PI3K',0.),('PI3K_basal',.1)]:
        for name,value in reset.items():
            rhs.roadrunner[name]=value
        for name,value in parameters.get(target,{}).values():
            rhs.roadrunner[name]=value*fraction
        late=solve(rhs,response,[0,300,900],rtol).y
        arms[target+'_'+str(fraction)]=read(late)
    return dict(variant=variant,rtol=rtol,sbml_sha256=sha256(xml.encode()).hexdigest(),gene_ids=identities,
                withdrawal_hours=48,EGF_nM=1.17,minutes_before_inhibition=[0,900],hours_after_EGF=[15,20,30],
                prior_nM=read(np.column_stack((prep,response))),arms_nM=arms,kinase_parameters=parameters,
                plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('variant',choices=['native','slow','gated'])
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    save(RESULTS/('benary_single_cell_'+args.variant+('_tight' if args.tight else '')+'.json.gz'),simulate(args.variant,args.tight))
