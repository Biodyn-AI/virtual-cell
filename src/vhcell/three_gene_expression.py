"""Source-only SPRY2 ownership controls and exactly bounded six-event retention."""
import hashlib
import io

import libsbml
import numpy as np

from vhcell.expression_events import BirthEvent

SPRY2_FORMS=('Sp', 'Sp_E1HE3', 'Sp_E1HE4', 'Sp_E2HE3', 'Sp_E2HE4', 'Sp_E3HE4', 'Sp_EE1E1', 'Sp_EE1E2', 'Sp_EE1E3', 'Sp_EE1E4', 'Sp_EE1EE1', 'Sp_EE1Ev3', 'Sp_EE1HE3', 'Sp_EE1HE4', 'Sp_FFrFFr', 'Sp_FFrFr', 'Sp_HE3E4', 'Sp_HE3Ev3', 'Sp_HE3HE4', 'Sp_HE4E4', 'Sp_HE4Ev3', 'Sp_HE4HE4', 'Sp_HGF_Met_HGF_Met', 'Sp_HGF_Met_Met', 'Sp_IIrIr', 'Sp_IIrIrI', 'Sp_INS_Isr_Isr', 'Sp_INS_Isr_Isr_INS', 'Sp_PPrPPr', 'Sp_PPrPr')
EVENTS=(BirthEvent('PTEN_RNA','vTC102','m_PTEN'),BirthEvent('PTEN_protein','vTL102','PTEN'),
 BirthEvent('DUSP6_RNA','vTC92','m_DUSP6'),BirthEvent('DUSP6_protein','vTL92','MKP3'),
 BirthEvent('SPRY2_RNA','vTC68','m_SPRY2'),BirthEvent('SPRY2_protein','vTL68','Sp'))
TIMES=(0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
CONDITION_NAMES=('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight','EGF_1nM_SPRY2_TCoff','EGF_1nM_SPRY2_TCoff_tight')
RETAINED_STATES=('m_PTEN','m_DUSP6','m_SPRY2','PTEN','MKP3',*SPRY2_FORMS,
 'E','EIF4E','ppERKnuc','pRSKnuc','ag_PTEN','ag_DUSP6','ag_SPRY2','ig_SPRY2')


def names(node):
    found={node.getName()} if node.isName() else set()
    for child in range(node.getNumChildren()):found.update(names(node.getChild(child)))
    return found


def read_source(sbml):
    document=libsbml.readSBMLFromString(sbml);model=document.getModel()
    if model is None or any(document.getError(i).getSeverity()>=libsbml.LIBSBML_SEV_ERROR for i in range(document.getNumErrors())):
        raise ValueError('Readable SBML required')
    if (model.getNumRules() or model.getNumEvents() or model.getNumInitialAssignments() or model.getNumFunctionDefinitions()
            or model.isSetConversionFactor() or any(s.isSetConversionFactor() for s in model.getListOfSpecies())):
        raise ValueError('Hidden state writes/functions/conversion factors unsupported')
    reaction_ids={r.getId() for r in model.getListOfReactions()}
    for reaction in model.getListOfReactions():
        law=reaction.getKineticLaw()
        if law is None or law.getMath() is None:raise ValueError('Explicit kinetic laws required')
        if names(law.getMath()) & reaction_ids:raise ValueError('Reaction-rate aliases hide dependencies')
    return document,model


def transcription_off(sbml):
    """Only zero two unique global vTC68 coefficients; preserve initial RNA."""
    document,model=read_source(sbml);targets=('k2788_1','k2788_2');usage={};original={}
    for reaction in model.getListOfReactions():
        law=reaction.getKineticLaw()
        if any(p.getId() in targets for p in [*law.getListOfLocalParameters(),*law.getListOfParameters()]):
            raise ValueError('A local parameter shadows the source control')
    for target in targets:
        parameter=model.getParameter(target)
        if parameter is None or not parameter.getConstant() or not np.isfinite(parameter.getValue()) or parameter.getValue()<=0:
            raise ValueError('Positive constant transcription coefficients required')
        usage[target]=[r.getId() for r in model.getListOfReactions() if target in names(r.getKineticLaw().getMath())]
        if usage[target]!=['vTC68']:raise ValueError('Only the exact RNA birth can own either coefficient')
        original[target]=parameter.getValue()
    reaction=model.getReaction('vTC68')
    if (reaction.getReversible() or reaction.getNumReactants() or reaction.getNumProducts()!=1
            or reaction.getProduct(0).getSpecies()!='m_SPRY2' or reaction.getProduct(0).getStoichiometry()!=1):
        raise ValueError('One owned SPRY2 RNA birth required')
    canonical=libsbml.writeSBMLToString(document)
    for target in targets:model.getParameter(target).setValue(0)
    candidate=libsbml.writeSBMLToString(document);restored=libsbml.readSBMLFromString(candidate)
    for target,value in original.items():restored.getModel().getParameter(target).setValue(value)
    if libsbml.writeSBMLToString(restored)!=canonical:raise ValueError('Unintended source structure change')
    return candidate,{'parameters_before':original,'parameters_after':dict.fromkeys(targets,0),'usage':usage,
        'all_other_structure_preserved':True,'initial_states_preserved':True,'candidate_sha256':hashlib.sha256(candidate.encode()).hexdigest()}


def audit_pool(sbml):
    """Prove all thirty-form transfers cancel and every loss is common k*form*V."""
    document,model=read_source(sbml)
    if {s.getId() for s in model.getListOfSpecies() if s.getId()=='Sp' or s.getId().startswith('Sp_')}!=set(SPRY2_FORMS):
        raise ValueError('The complete explicitly reviewed SPRY2 form set changed')
    compartment=model.getCompartment('Cytoplasm')
    if compartment is None or not compartment.getConstant() or not np.isfinite(compartment.getSize()) or compartment.getSize()<=0:
        raise ValueError('Positive constant Cytoplasm required')
    for name in SPRY2_FORMS:
        species=model.getSpecies(name)
        if (species.getCompartment()!='Cytoplasm' or species.getBoundaryCondition() or species.getConstant()
                or species.getHasOnlySubstanceUnits() or not species.isSetInitialConcentration()
                or not np.isfinite(species.getInitialConcentration()) or species.getInitialConcentration()<0):
            raise ValueError('Dynamic nonnegative initialized cytoplasmic forms required')
    positives={};losses={};transfers=0
    for reaction in model.getListOfReactions():
        delta=0;involved=False
        for sign,references in [(-1,reaction.getListOfReactants()),(1,reaction.getListOfProducts())]:
            for ref in references:
                if ref.getSpecies() in SPRY2_FORMS:
                    if not ref.getConstant() or ref.isSetStoichiometryMath():raise ValueError('Constant pool stoichiometry required')
                    involved=True;delta+=sign*ref.getStoichiometry()
        if not involved:continue
        if delta==0:transfers+=1;continue
        if delta>0:positives[reaction.getId()]=delta;continue
        law=reaction.getKineticLaw();math=law.getMath()
        if (delta!=-1 or reaction.getReversible() or reaction.getNumReactants()!=1 or reaction.getNumProducts()
                or reaction.getReactant(0).getStoichiometry()!=1 or law.getNumLocalParameters() or law.getNumParameters()
                or math.getType()!=libsbml.AST_TIMES):
            raise ValueError('Each loss must be one unshadowed first-order pool destruction')
        # SBML parsers may represent the same three-factor product as nested
        # binary times nodes. Flatten only times, without rewriting source math.
        def factors(node):
            if node.getType()==libsbml.AST_TIMES:
                return [item for i in range(node.getNumChildren()) for item in factors(node.getChild(i))]
            return [node.getName() if node.isName() else None]
        factor=factors(math)
        if len(factor)!=3:raise ValueError('Exactly three named loss factors required')
        form=reaction.getReactant(0).getSpecies();parameter=model.getParameter(factor[0] or '')
        if (factor[1:]!=[form,'Cytoplasm'] or parameter is None or not parameter.getConstant()
                or not np.isfinite(parameter.getValue()) or parameter.getValue()<0):
            raise ValueError('Literal k*form*Cytoplasm loss law required')
        losses[reaction.getId()]={'form':form,'parameter':parameter.getId(),'value':parameter.getValue()}
    if (positives!={'vTL68':1} or len(losses)!=30 or {v['form'] for v in losses.values()}!=set(SPRY2_FORMS)
            or len({v['value'] for v in losses.values()})!=1):raise ValueError('Unique birth and one common loss per form required')
    birth=model.getReaction('vTL68')
    if birth.getNumReactants() or birth.getNumProducts()!=1 or birth.getProduct(0).getSpecies()!='Sp':
        raise ValueError('A new SPRY2 chain must have one sole Sp birth product')
    return {'form_count':30,'forms':list(SPRY2_FORMS),'positive_columns':positives,'losses':losses,'zero_transfer_columns':transfers,
        'common_decay':next(iter(losses.values()))['value'],'volume_litre':compartment.getSize(),
        'initial_pool_nM':sum(model.getSpecies(s).getInitialConcentration() for s in SPRY2_FORMS),
        'balance':'d(Vc*sumC)/dt = vTL68 - common_decay*Vc*sumC; source amount convention, not measured physical turnover.'}


def pack_records(records):
    """ZIP_STORED makes byte count independent of values, including invalid ones."""
    if len(records)!=6:raise ValueError('Exactly six registered records required')
    values={}
    for key,shape in [('states',(10,43)),('births',(10,6)),('rates',(10,6))]:
        arrays=[np.asarray(r[key],dtype='<f8') for r in records]
        if any(a.shape!=shape for a in arrays):raise ValueError('Exact retained array shapes required')
        values[key]=np.stack(arrays)
    text=lambda labels:np.asarray(labels,dtype='S'+str(max(map(len,labels))))
    values.update(times=np.asarray(TIMES,dtype='<f8'),condition_ids=np.arange(6,dtype='u1'),state_ids=np.arange(43,dtype='<u2'),
        event_ids=np.arange(6,dtype='u1'),condition_labels=text(CONDITION_NAMES),state_labels=text(RETAINED_STATES),
        event_labels=text(tuple(e.name for e in EVENTS)),reaction_labels=text(tuple(e.reaction for e in EVENTS)),
        product_labels=text(tuple(e.product for e in EVENTS)))
    stream=io.BytesIO();np.savez(stream,**values);body=stream.getvalue()
    if len(body)>32768:raise ValueError('Retained raw32KiB cap')
    return body


def raw_size():
    return len(pack_records([{'states':np.zeros((10,43)),'births':np.zeros((10,6)),'rates':np.zeros((10,6))} for _ in range(6)]))
