"""Install a drug-dependent, delayed RNA production response and forecast a held palbociclib dose series."""
import argparse
from hashlib import sha256
from math import log2
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from fit_palbo_rna_synthesis import FIT,PLAN,serial_fraction
from forecast_ccne2_medium_release import cdk_rate
from freeze_lincs_drug_dose import DOSES
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from vhcell.rna_regulation_profiles import build_research_profile,PROFILE_DIGESTS
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

RESPONSE='cdk_inhibition_response'
INPUT='cdk_inhibition_input'


def build(parent,strength):
    require(strength in ('native','shrunk','full') and sha256(parent.encode()).hexdigest()==PROFILE_DIGESTS['flat90-pol2'],
            'Unregistered baseline or CDK response strength')
    require(sha(FIT)=='b911d62914c7acc696d1d50c0b81fad668b06ab18848b0b0c978e81ad94de9c1','CDK RNA calibration changed')
    if strength=='native':
        return parent,{}
    fit=read_json(FIT)
    document=libsbml.readSBMLFromString(parent);model=document.getModel()
    require(model.getParameter('cycle_response_seconds').getValue()==fit['lag_hours']*3600,'Cycle response lag changed')
    state=model.createSpecies();state.setId(RESPONSE);state.setCompartment('Cytoplasm');state.setSubstanceUnits(model.getSubstanceUnits())
    state.setInitialConcentration(0.);state.setHasOnlySubstanceUnits(False);state.setBoundaryCondition(False);state.setConstant(False)
    p=model.createParameter();p.setId(INPUT);p.setUnits('dimensionless');p.setConstant(True);p.setValue(0.)
    # Scaling the response concentration with the existing activity scale keeps the promoter multiplier dimensionless.
    for phase,formula in [('birth',INPUT+'*dusp6_activity_scale'),('loss',RESPONSE)]:
        reaction=model.createReaction();reaction.setId(RESPONSE+'_'+phase);reaction.setReversible(False)
        participant=reaction.createProduct() if phase=='birth' else reaction.createReactant()
        participant.setSpecies(RESPONSE);participant.setConstant(True);participant.setStoichiometry(1.)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula('Cytoplasm*'+formula+'/cycle_response_seconds'))
    selected={g:r[strength] for g,r in fit['genes'].items() if r[strength]!=1.}
    edited={}
    for reaction in model.getListOfReactions():
        if reaction.getNumProducts()!=1:
            continue
        name=reaction.getProduct(0).getSpecies()
        if not name.startswith('m_') or name[2:] not in selected:
            continue
        g=name[2:];factor=selected[g]
        require(g not in edited and reaction.getId().startswith('vTC') and 1/16<=factor<=16,'Unexpected RNA reaction or factor')
        edited[g]=reaction.getId()
        parameter=model.createParameter();parameter.setId('cdk_inhibition_factor_'+g);parameter.setUnits('dimensionless')
        parameter.setConstant(True);parameter.setValue(factor)
        reaction.createModifier().setSpecies(RESPONSE)
        law=reaction.getKineticLaw();old=libsbml.formulaToL3String(law.getMath())
        new=f'({old})*(1+(cdk_inhibition_factor_{g}-1)*{RESPONSE}/dusp6_activity_scale)'
        require(law.setMath(libsbml.parseL3Formula(new))==libsbml.LIBSBML_OPERATION_SUCCESS,'Cannot install CDK RNA response')
    require(edited.keys()==selected.keys(),'Missing regulated RNA birth')
    return libsbml.writeSBMLToString(document),edited


def simulate(strength,tight,export):
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    xml,edited=build(parent,strength)
    if export is not None:
        export.write_text(xml)
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    rb=cdk_rate(model)
    fit=read_json(FIT)['genes']
    rhs=ConcentrationRHS(xml,{g:{'E':1.56,'INS':861.}.get(g,0.) for g in LIGANDS})
    genes=list(fit);indices=[rhs.species.index('m_'+g) for g in genes]
    minutes=[0,180,1440];tol=1e-9 if tight else 1e-7
    prep=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
    responses={};reduced={}
    for d in (0.,.04,.12,.37,1.11,3.33,10.):
        u=min(d,1.)
        rhs.roadrunner['k320_1']=rb*(1-.9*u)
        if edited:
            rhs.roadrunner[INPUT]=u
        stock=solve(rhs,prep,minutes,tol).y
        if d==0.:
            vehicle=stock[indices].copy()
        elif d==1.11:
            saturated=stock[indices].copy()
        elif d>1.11:
            np.testing.assert_allclose(stock[indices],saturated,rtol=1e-12,atol=0.)
        require(stock[indices].min()>0,'Nonpositive RNA after CDK inhibition')
        curve=np.log2(stock[indices]/vehicle)
        responses[str(d)]=dict(zip(genes,curve.tolist()))
        reduced[str(d)]={g:[log2(1+(r.get(strength,1.)-1)*u*serial_fraction(t/60,r['half_minutes']/60)) for t in minutes]
                         for g,r in fit.items()}
    require(set(float(k) for k in responses)=={0.,*DOSES},'Incomplete assay doses')
    return dict(strength=strength,sbml_sha256=sha256(xml.encode()).hexdigest(),rtol=tol,edited_reactions=edited,
                input_sha256=sha(FIT),script_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN),minutes=minutes,
                live_log2=responses,closed_form_log2=reduced)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('strength',choices=['native','shrunk','full'])
    cli.add_argument('--tight',action='store_true');cli.add_argument('--export-sbml',type=Path)
    args=cli.parse_args()
    save(RESULTS/('palbociclib_dose_'+args.strength+('_tight' if args.tight else '')+'.json.gz'),
         simulate(args.strength,args.tight,args.export_sbml))
