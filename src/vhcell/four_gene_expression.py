"""PIK3C2A source ownership and conditional reference-birth bounds.

The old six observers remain unchanged. This module adds no biological writer,
and the stock identity is distinct from the nonnegative-source decay envelope.
"""
from fractions import Fraction
import math

import libsbml
import numpy as np

from vhcell.expression_events import BirthEvent
from vhcell.three_gene_expression import EVENTS as OLD_EVENTS, TIMES, CONDITION_NAMES, read_source

RECEPTOR_PREFIXES=('pEE1E2','pEE1Ev3','pEE1E1','pEE1EE1','pEE1E3','pEE1HE3',
    'pEE1E4','pEE1HE4','pE2HE3','pHE3Ev3','pE1HE3','pHE3E4','pHE3HE4','pE2HE4',
    'pHE4Ev3','pE1HE4','pE3HE4','pHE4E4','pHE4HE4','pHGF_Met_Met','pHGF_Met_HGF_Met',
    'pPPrPPr','pPPrPr','pFFrFFr','pFFrFr','pIIrIr_IRS','pINS_Isr_Isr_IRS',
    'pIIrIrI_IRS','pINS_Isr_Isr_INS_IRS')
RECEPTOR_FORMS=tuple(s+'_PI3K2' for s in RECEPTOR_PREFIXES)
LIPID_FORMS=tuple(s+'_PIP' for s in RECEPTOR_FORMS)
PIK3C2A_FORMS=('PI3K2',*RECEPTOR_FORMS,*LIPID_FORMS)
EVENTS=(*OLD_EVENTS,BirthEvent('PIK3C2A_RNA','vTC81','m_PIK3C2A'),
    BirthEvent('PIK3C2A_protein','vTL81','PI3K2'))
PIK_INPUTS=('m_PIK3C2A','ag_PIK3C2A','ig_PIK3C2A','EIF4E')


def _signature(node):
    """Normalize associative syntax only, without algebraically changing laws."""
    if node.isName():return ('name',node.getName())
    if node.isInteger():return ('number',str(Fraction(node.getInteger())))
    if node.isReal():return ('number',str(Fraction(str(node.getReal()))))
    kind=node.getType();children=[]
    for i in range(node.getNumChildren()):
        child=node.getChild(i);value=_signature(child)
        if kind in (libsbml.AST_TIMES,libsbml.AST_PLUS) and child.getType()==kind:children.extend(value[1])
        else:children.append(value)
    return (kind,tuple(children))


def _factors(node):
    if node.getType()==libsbml.AST_TIMES:
        return [v for i in range(node.getNumChildren()) for v in _factors(node.getChild(i))]
    return [node.getName() if node.isName() else None]


def _outward(value):
    number=float(value)
    return float(np.nextafter(number,np.inf)) if Fraction.from_float(number)<value else number


def audit_pik3c2a(sbml):
    """Prove closed promoter/RNA owners and every 59-form protein column."""
    document,model=read_source(sbml)  # Keep the document alive with borrowed nodes.
    volume=model.getCompartment('Cytoplasm')
    if volume is None or not volume.getConstant() or not math.isfinite(volume.getSize()) or volume.getSize()<=0:
        raise ValueError('Positive fixed cytoplasmic volume required')
    if {s.getId() for s in model.getListOfSpecies() if 'PI3K2' in s.getId()}!=set(PIK3C2A_FORMS):
        raise ValueError('Complete literal PI3K2 form set required')
    initials={}
    for name in (*PIK3C2A_FORMS,*PIK_INPUTS):
        species=model.getSpecies(name)
        if (species is None or species.getCompartment()!='Cytoplasm' or species.getConstant()
                or species.getBoundaryCondition() or species.getHasOnlySubstanceUnits()
                or not species.isSetInitialConcentration() or not math.isfinite(species.getInitialConcentration())
                or species.getInitialConcentration()<0):raise ValueError('Dynamic initialized cytoplasmic owners required')
        initials[name]=species.getInitialConcentration()
    parameters={}
    for name in ('k2519','k2660','k2801_1','k2801_2','k2942','k83_1','k83_2'):
        parameter=model.getParameter(name)
        if parameter is None or not parameter.getConstant() or not math.isfinite(parameter.getValue()) or parameter.getValue()<=0:
            raise ValueError('Positive constant PIK3C2A parameters required')
        parameters[name]=parameter.getValue()
    formulas={'vGac81':'k2519*ig_PIK3C2A','vGin81':'k2660*ag_PIK3C2A',
        'vTC81':'(k2801_1*ag_PIK3C2A+k2801_2*ag_PIK3C2A*0)*Cytoplasm',
        'vTCd81':'k2942*m_PIK3C2A*Cytoplasm',
        'vTL81':'k83_1*m_PIK3C2A*(EIF4E/(k83_2+EIF4E))*Cytoplasm'}
    owners={'vGac81':({'ig_PIK3C2A':1},{'ag_PIK3C2A':1}),
        'vGin81':({'ag_PIK3C2A':1},{'ig_PIK3C2A':1}),
        'vTC81':({},{'m_PIK3C2A':1}),'vTCd81':({'m_PIK3C2A':1},{}),'vTL81':({},{'PI3K2':1})}
    positive={};losses={};transfers=[];writes={name:[] for name in PIK_INPUTS[:3]}
    for reaction in model.getListOfReactions():
        rid=reaction.getId();sides=[];delta=Fraction(0);involved=False
        for sign,refs in [(-1,reaction.getListOfReactants()),(1,reaction.getListOfProducts())]:
            side={}
            for ref in refs:
                if not ref.getConstant() or ref.isSetStoichiometryMath():raise ValueError('Constant source stoichiometry required')
                name=ref.getSpecies();coefficient=Fraction(str(ref.getStoichiometry()))
                side[name]=side.get(name,Fraction(0))+coefficient
                if name in PIK3C2A_FORMS:delta+=sign*coefficient;involved=True
            sides.append(side)
        for name in writes:
            if any(name in side for side in sides):writes[name].append(rid)
        if rid not in formulas and not involved:continue
        law=reaction.getKineticLaw()
        if reaction.getReversible() or law.getNumLocalParameters() or law.getNumParameters():
            raise ValueError('Unshadowed irreversible PIK source laws required')
        if rid in formulas:
            if tuple(sides)!=owners[rid] or _signature(law.getMath())!=_signature(libsbml.parseL3Formula(formulas[rid])):
                raise ValueError('Literal PIK3C2A source owner/law changed')
        if not involved:continue
        if delta==0:transfers.append(rid);continue
        if delta>0:positive[rid]=float(delta);continue
        factors=_factors(law.getMath())
        if (delta!=-1 or len(sides[0])!=1 or sides[1] or len(factors)!=3
                or sides[0].get(factors[1])!=1 or factors[1] not in PIK3C2A_FORMS or factors[2]!='Cytoplasm'):
            raise ValueError('One literal first-order loss per protein form required')
        parameter=model.getParameter(factors[0] or '')
        if parameter is None or not parameter.getConstant() or not math.isfinite(parameter.getValue()) or parameter.getValue()<=0:
            raise ValueError('Positive constant protein loss required')
        losses[rid]={'form':factors[1],'parameter':parameter.getId(),'value':parameter.getValue()}
    expected_transfers={f'vRP{group}_{i}' for group in (17,18,31,32,33) for i in range(1,30)}
    if (positive!={'vTL81':1} or len(losses)!=59 or {v['form'] for v in losses.values()}!=set(PIK3C2A_FORMS)
            or len(transfers)!=145 or set(transfers)!=expected_transfers
            or set(writes['m_PIK3C2A'])!={'vTC81','vTCd81'}
            or any(set(writes[n])!={'vGac81','vGin81'} for n in PIK_INPUTS[1:3])):
        raise ValueError('Unique births/RNA/promoter owners and complete pool columns required')
    # The source decimal initializer is stationary. The bound itself uses exact
    # fractions of runtime float values and rounds outward, preserving both facts.
    decimal=lambda value:Fraction(str(value));f=Fraction.from_float
    active=initials['ag_PIK3C2A'];inactive=initials['ig_PIK3C2A']
    stationary=decimal(parameters['k2519'])*decimal(inactive)==decimal(parameters['k2660'])*decimal(active)
    if not stationary:raise ValueError('Stationary literal PIK3C2A promoter initializer required')
    total=f(active)+f(inactive)
    active_bound=max(f(active),total*f(parameters['k2519'])/(f(parameters['k2519'])+f(parameters['k2660'])))
    birth=f(parameters['k2801_1'])*active_bound
    rna_bound=max(f(initials['m_PIK3C2A']),birth/f(parameters['k2942']))
    scale=f(volume.getSize())*f(1e-9);constant=parameters['k2801_1']*active*volume.getSize()*1e-9
    return {'form_count':59,'forms':list(PIK3C2A_FORMS),'positive_columns':positive,'losses':losses,
        'zero_transfer_columns':145,'decay_min':min(v['value'] for v in losses.values()),
        'decay_max':max(v['value'] for v in losses.values()),'volume_litre':volume.getSize(),
        'initial_pool_nM':sum(initials[n] for n in PIK3C2A_FORMS),'parameters':parameters,
        'promoter':{'active0_nM':active,'inactive0_nM':inactive,'stationary_initial_decimal':True,
            'clock':'Native vGac/vGin lack volume; no clock correction or physical gene-copy inference.'},
        'RNA_initial_nM':initials['m_PIK3C2A'],'RNA_birth_constant_mol_s':constant,
        'birth_rate_ceiling_mol_s':{'PIK3C2A_RNA':_outward(birth*scale),
            'PIK3C2A_protein':_outward(f(parameters['k83_1'])*rna_bound*scale)},
        'bound_proof':{'active_max_nM':_outward(active_bound),'RNA_max_nM':_outward(rna_bound),
            'conditional_on_nonnegative_source_inputs':True,
            'scope':'Closed promoter/RNA and EIF4E saturation give birth ceilings. Continuous stock-loss envelopes additionally require every protein form and external binding partner nonnegative; aggregate alone is insufficient.'}}


def pik_rna_reference(proof,times):
    times=np.asarray(times,dtype=float)
    if times.ndim!=1 or not times.size or not np.isfinite(times).all() or np.any(times<0) or np.any(np.diff(times)<=0):
        raise ValueError('Finite nonnegative ordered source times required')
    p=proof['parameters'];promoter=proof['promoter'];active=promoter['active0_nM']
    total=active+promoter['inactive0_nM'];q=(p['k2519']+p['k2660'])/proof['volume_litre']
    equilibrium=total*p['k2519']/(p['k2519']+p['k2660']);delta=active-equilibrium
    slow=np.exp(-p['k2942']*times);fast=np.exp(-q*times)
    transient=times*slow if q==p['k2942'] else (slow-fast)/(q-p['k2942'])
    # Literal source decimals have delta=0. Retain the tiny possible binary
    # initializer transient without changing any analytic acceptance tolerance.
    rna=(proof['RNA_initial_nM']*slow+p['k2801_1']*equilibrium*(-np.expm1(-p['k2942']*times))/p['k2942']
        +p['k2801_1']*delta*transient)
    births=p['k2801_1']*(equilibrium*times+delta*(-np.expm1(-q*times))/q)*proof['volume_litre']*1e-9
    return rna,births


def pik_pool_diagnostics(values,proof):
    """Retain signed forms; do not certify a continuous numerical envelope."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=59 or not values.size or not np.isfinite(values).all():
        raise ValueError('Finite complete 59-form values required')
    stock=values.sum(axis=1)
    if np.any(stock<0):raise ValueError('PI3K2 aggregate stock is negative')
    decay={v['form']:v['value'] for v in proof['losses'].values()}
    loss=values@np.asarray([decay[name] for name in PIK3C2A_FORMS])
    return {'component_minimum_nM':float(values.min()),'negative_component_cells':int((values<0).sum()),
        'aggregate_minimum_nM':float(stock.min()),'aggregate_nM':stock.tolist(),'weighted_loss_nM_s':loss.tolist(),
        'all_components_exactly_nonnegative':bool(np.all(values>=0)),
        'continuous_envelope_certified':False,'scope':'Sampled signed values and exact source identity; conditional continuous nonnegative-source envelope only.'}
