"""Apply the calibrated RNA program to the complete mammary signaling and expression SBML."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_ccne2_medium_release import cdk_rate
from lineage_clock import load, save
from rb_rna_clock import checked, summary
from vhcell.rna_regulation_profiles import build_research_profile, PROFILE_DIGESTS
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

REFS=Path(__file__).resolve().parents[1]/'results'
FROZEN={'rb_rna_lineage_frozen.json.gz':'8a1b51ce50149d61e5bb332e29b5a44c90bc10b9a68da4fe74bad771026b37a6',
        'rb_rna_lineage_scores.json.gz':'73fad1d0abc8a45f65563552781a49e6fcce4d2fc026666c048560b1fb8e20cd'}


def install(xml, production, editable=False):
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    if model.getParameter('palbo_first_input') or model.getParameter('cycle_response_seconds').getValue()!=28800.:
        raise ValueError('Expected untreated model with registered recruitment time')
    if not all(np.isfinite([a,b]).all() and min(a,b)>=1/16 and max(a,b)<=16 for a,b in production.values()):
        raise ValueError('Production outside the calibrated bounds')
    for phase in ('first','late'):
        name=f'palbo_{phase}_state'
        state=model.createSpecies();state.setId(name);state.setCompartment('Cytoplasm')
        if model.isSetSubstanceUnits():
            state.setSubstanceUnits(model.getSubstanceUnits())
        state.setInitialConcentration(0.);state.setHasOnlySubstanceUnits(False)
        state.setBoundaryCondition(False);state.setConstant(False)
        param=model.createParameter();param.setId(f'palbo_{phase}_input');param.setUnits('dimensionless')
        param.setConstant(True);param.setValue(0.)
        for term,drive in [('birth',param.getId()+'*dusp6_activity_scale'),('loss',name)]:
            reaction=model.createReaction();reaction.setId(name+'_'+term);reaction.setReversible(False)
            obj=reaction.createProduct() if term=='birth' else reaction.createReactant()
            obj.setSpecies(name);obj.setStoichiometry(1.);obj.setConstant(True)
            reaction.createKineticLaw().setMath(libsbml.parseL3Formula(f'Cytoplasm*{drive}/cycle_response_seconds'))
    bindings={}
    for reaction in model.getListOfReactions():
        if reaction.getNumProducts()!=1:
            continue
        product=reaction.getProduct(0).getSpecies()
        if not product.startswith('m_') or product[2:] not in production:
            continue
        gene=product[2:]
        if gene in bindings or not reaction.getId().startswith('vTC'):
            raise ValueError(f'Unrecognized birth for {gene}')
        bindings[gene]=reaction.getId()
        first,late=production[gene]
        if editable:
            names=[]
            for phase,value in [('first',first),('late',late)]:
                param=model.createParameter();param.setId(f'palbo_{phase}_rate_{gene}')
                param.setValue(float(value));param.setUnits('dimensionless');param.setConstant(True)
                names.append(param.getId())
            first,late=names
        for phase in ('first','late'):
            reaction.createModifier().setSpecies(f'palbo_{phase}_state')
        law=reaction.getKineticLaw()
        old=libsbml.formulaToL3String(law.getMath())
        multiplier=f'1+(({first}-1)*palbo_first_state+({late}-{first})*palbo_late_state)/dusp6_activity_scale'
        if law.setMath(libsbml.parseL3Formula(f'({old})*({multiplier})'))!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f'Invalid RNA multiplier for {gene}')
    if set(production)!=set(bindings):
        raise ValueError(f'Unmapped RNAs {sorted(set(production)-set(bindings))}')
    return libsbml.writeSBMLToString(doc),bindings


def receptor_context(xml):
    return ConcentrationRHS(xml,{key:{'E':1.56,'INS':861.}.get(key,0.) for key in LIGANDS})


def windows(rhs, initial, indices, program_on, kinase_inhibited, rb_rate, tolerance):
    rr=rhs.roadrunner
    rr['k320_1']=rb_rate*(.55 if kinase_inhibited else 1.)  # Existing 0.5 µM intervention: 0.9×0.5 inhibition.
    rr['palbo_first_input']=float(program_on)
    rr['palbo_late_input']=0.
    one=solve(rhs,initial,[0,1440],tolerance).y[:,-1]
    rr['palbo_late_input']=float(program_on)
    two=solve(rhs,one,[0,1440],tolerance).y[:,-1]
    return np.asarray([one[indices],two[indices]])


def simulate(parent, genes_by_line, reference_vehicle, tolerance, ablations=False):
    outputs={}
    for line in ('MCF7','T47D'):
        gene_data=genes_by_line[line]
        expression,bindings=install(parent,{g:r['production'] for g,r in gene_data.items()})
        rhs=receptor_context(expression)
        rb_rate=cdk_rate(libsbml.readSBMLFromString(expression).getModel().clone())
        genes=sorted(bindings)
        indices=[rhs.species.index('m_'+g) for g in genes]
        initial=solve(rhs,rhs.initial_state,[0,1440],tolerance).y[:,-1]
        vehicle=windows(rhs,initial,indices,False,False,rb_rate,tolerance)
        drug=windows(rhs,initial,indices,True,True,rb_rate,tolerance)
        if np.any((drug<=0)|(vehicle<=0)):
            raise ValueError('Nonpositive RNA stock')
        outputs[line]=dict(genes=genes, log2_by_hour=dict(zip(['24','48'],np.log2(drug/vehicle).tolist())),
          species=len(rhs.species), xml_sha256=sha256(expression.encode()).hexdigest(),bindings=bindings,
          max_vehicle_log2_difference=float(np.max(abs(np.log2(vehicle/reference_vehicle)))))
        if ablations:
            components={}
            for name,program,kinase in [('program_only',True,False),('kinase_only',False,True)]:
                single=windows(rhs,initial,indices,program,kinase,rb_rate,tolerance)
                components[name]=dict(zip(['24','48'],np.log2(single/vehicle).tolist()))
            outputs[line]['ablations']=components
    return outputs


def run(parent, genes_by_line):
    genes=sorted(genes_by_line['MCF7'])
    native=receptor_context(parent)
    # Compare the complete 24 h conditioning plus two treatment clocks in a separate native solve.
    reference=solve(native,native.initial_state,[0,1440,2880,4320],1e-8).y
    ctrl=reference[[native.species.index('m_'+g) for g in genes],2:].T
    standard=simulate(parent,genes_by_line,ctrl,1e-7,ablations=True)
    tight=simulate(parent,genes_by_line,ctrl,1e-8)
    assay=load(checked(REFS,'rb_rna_lineage_scores.json.gz',FROZEN))['panels']
    scores={}
    for line in assay:
        use='T47D' if line=='T47D' else 'MCF7'
        compact=genes_by_line[line]
        numeric={}
        for label,simulation in [('standard',standard),('tight',tight)]:
            r=simulation[use]
            numeric[label]=dict(zip(r['genes'],r['log2_by_hour']['48']))
        numeric.update({m:dict(zip(standard[use]['genes'],clocks['48']))
                        for m,clocks in standard[use]['ablations'].items()})
        scores[line]={}
        for norm in ('median_ratio','CPM'):
            observed=assay[line]['2'][norm]['genes']
            rows={g:dict(observed=r['observed'],forecast={'full_standard':numeric['standard'][g],
                  'full_tight':numeric['tight'][g], 'reduced':compact[g]['by_day']['2']['two_stage'],
                  'program_only':numeric['program_only'][g], 'kinase_only':numeric['kinase_only'][g],
                  'donor_abundance_mean':float(np.log2((2.**r['forecast']['wt_donor_025']+
                                                       2.**r['forecast']['wt_donor_05'])/2)),
                  'constant':0.}) for g,r in observed.items()}
            scores[line][norm]=summary(rows)
    max_diff=max(float(np.max(abs(np.array(standard[line]['log2_by_hour'][h])-tight[line]['log2_by_hour'][h])))
                 for line in standard for h in ('24','48'))
    return dict(standard=standard,tight=tight,scores=scores,max_numerical_delta_log2=max_diff,
                parent_sha256=PROFILE_DIGESTS['flat90-pol2'],source_sha256=FROZEN)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('--export-sbml',choices=('MCF7','T47D','CAMA1'))
    args=cli.parse_args()
    parent,_=build_research_profile(background(),'flat90-pol2',REFS)
    lines=load(checked(REFS,'rb_rna_lineage_frozen.json.gz',FROZEN))['lines']
    if args.export_sbml:
        expression,_=install(parent,{g:r['production'] for g,r in lines[args.export_sbml].items()})
        args.output.write_text(expression)
    else:
        save(args.output,run(parent,lines))
