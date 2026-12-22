"""Conditionally slow loss of the EIF4EBP1–EIF4E complex at fixed native starting stocks."""
from math import isfinite, log
import re

import libsbml


def balance_scales(*, complex_loss, other_loss, desired_loss, birth_bp, birth_eif):
    values=(complex_loss,other_loss,desired_loss,birth_bp,birth_eif)
    if not all(isfinite(v) for v in values) or min(complex_loss,desired_loss,birth_bp,birth_eif)<=0 or other_loss<0:
        raise ValueError('Invalid basal amount fluxes or target loss')
    factor=(desired_loss-other_loss)/complex_loss
    saved=(1.-factor)*complex_loss
    scales={'complex_loss':factor,'EIF4EBP1_birth':1.-saved/birth_bp,'EIF4E_birth':1.-saved/birth_eif}
    if any(not 0<v<=1 for v in scales.values()):
        raise ValueError('Target timescale is infeasible with complex protection and positive native births')
    return scales


def apply_protection(sbml,scales):
    """Only uniquely used native parameters may be edited, preserving the shared reaction stoichiometry."""
    mapping={'complex_loss':('vPd83','k2432','k2432 * EIF4EBP1_EIF4E * Cytoplasm'),
             'EIF4EBP1_birth':('vTL123','k125_1','k125_1 * m_EIF4EBP1 * (EIF4E / (k125_2 + EIF4E)) * Cytoplasm'),
             'EIF4E_birth':('vTL131','k133_1','k133_1 * m_EIF4E * (EIF4E / (k133_2 + EIF4E)) * Cytoplasm')}
    doc=libsbml.readSBMLFromString(sbml)
    model=doc.getModel()
    for label,(identifier,parameter,formula) in mapping.items():
        reaction=model.getReaction(identifier)
        if reaction is None or libsbml.formulaToL3String(reaction.getKineticLaw().getMath())!=formula:
            raise ValueError('Unexpected native kinetics for '+identifier)
        pattern=re.compile(r'(?<!\w)'+parameter+r'(?!\w)')
        uses=[r.getId() for r in model.getListOfReactions() if pattern.search(libsbml.formulaToL3String(r.getKineticLaw().getMath()))]
        if uses!=[identifier] or any(pattern.search(libsbml.formulaToL3String(rule.getMath())) for rule in model.getListOfRules()):
            raise ValueError('Parameter is shared outside its intended reaction '+parameter)
        prop=model.getParameter(parameter)
        if not 0<scales[label]<=1 or prop.setValue(prop.getValue()*scales[label])!=libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError('Unable to set protection coefficient '+parameter)
    return libsbml.writeSBMLToString(doc)


def calibration(rhs,model,table,half_hours):
    """Inventory reaction extents by native stoichiometry at the common unperturbed initial state."""
    import csv
    from io import StringIO
    from xml.etree import ElementTree as ET
    xml=ET.fromstring(model)
    volumes={v.get('id'):float(v.get('size')) for v in xml.iterfind('.//{*}compartment')}
    species={s.get('id'):s.get('compartment') for s in xml.iterfind('.//{*}species')}
    weights={g:{} for g in ('EIF4EBP1','EIF4E','G2')}
    for row in csv.DictReader(StringIO(table),delimiter='\t'):
        for g in weights:
            if float(row[g])>0:
                weights[g][row['']]=float(row[g])
    rhs(0.,rhs.initial_state)
    inventory={}
    for g,pool in weights.items():
        sources,sinks={},{}
        for reaction in xml.iterfind('.//{*}reaction'):
            amount=0.
            for tag,sign in [('listOfReactants',-1),('listOfProducts',1)]:
                amount+=sign*sum(pool.get(t.get('species'),0.)*float(t.get('stoichiometry','1'))
                                 for t in reaction.iterfind(f'./{{*}}{tag}/{{*}}speciesReference'))
            if amount:
                rid=reaction.get('id')
                (sources if amount>0 else sinks)[rid]=abs(amount)*float(rhs.roadrunner[rid])
        stock=sum(rhs.initial_state[rhs.species.index(s)]*count*volumes[species[s]] for s,count in pool.items())
        inventory[g]=dict(source_reactions=sources,sink_reactions=sinks,stock_nmol=float(stock),
                          basal_loss_half_hours=log(2.)*stock/sum(sinks.values())/3600.)
    bp,eif=inventory['EIF4EBP1'],inventory['EIF4E']
    if (set(bp['source_reactions'])!={'vTL123'} or set(eif['source_reactions'])!={'vTL131'} or
            set(bp['sink_reactions'])!={'vTLCd100','vPd48','vPd72','vPd83'} or
            bp['sink_reactions']['vPd83']!=eif['sink_reactions']['vPd83']):
        raise ValueError('Unexpected source or complex-loss stoichiometry')
    shared=bp['sink_reactions']['vPd83']
    total=sum(bp['sink_reactions'].values())
    goal=log(2.)*bp['stock_nmol']/(3600.*half_hours)
    return inventory,balance_scales(complex_loss=shared,other_loss=total-shared,desired_loss=goal,
                                    birth_bp=bp['source_reactions']['vTL123'],birth_eif=eif['source_reactions']['vTL131'])
