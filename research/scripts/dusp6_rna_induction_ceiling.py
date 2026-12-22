"""Check the source equations that bound every matched DUSP6 RNA fold change."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SEAL = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
ACTIVE, INACTIVE, RNA = 'ag_DUSP6','ig_DUSP6','m_DUSP6'
DELTA = {'vGac92': {ACTIVE:1, INACTIVE:-1}, 'vGin92': {ACTIVE:-1, INACTIVE:1},
         'vTC92': {RNA:1}, 'vTCd92': {RNA:-1}}


def maximum_ratio(basal, inducible):
    if basal <= 0 or inducible < 0:
        raise ValueError('the ceiling requires positive leak and nonnegative inducible production')
    return 1 + inducible / basal


def expression(node):
    tag = node.tag.split('}')[-1]
    if tag in ('ci','cn'):
        return node.text.strip()
    if tag != 'apply':
        raise ValueError('unexpected kinetic-law operator')
    return (node[0].tag.split('}')[-1], *(expression(child) for child in node[1:]))


def audit(source):
    if hashlib.sha256(source).hexdigest() != SEAL:
        raise ValueError('expected the exact native SBML source')
    root = ET.fromstring(source)
    model = root.find('{*}model')
    for tag in ('listOfRules','listOfEvents','listOfInitialAssignments','listOfFunctionDefinitions'):
        assert not len(model.findall('{*}'+tag+'/*'))
    assert model.get('conversionFactor') is None
    species = {s.get('id'):s for s in model.findall('{*}listOfSpecies/{*}species')}
    volume, = [c for c in model.findall('{*}listOfCompartments/{*}compartment') if c.get('id')=='Cytoplasm']
    assert volume.get('constant')=='true' and Fraction(volume.get('size'))>0
    for name in (ACTIVE,INACTIVE,RNA):
        s = species[name]
        assert s.get('compartment')=='Cytoplasm' and s.get('hasOnlySubstanceUnits')=='false'
        assert s.get('constant')==s.get('boundaryCondition')=='false' and s.get('conversionFactor') is None
        assert Fraction(s.get('initialConcentration'))>0

    # Check every source reaction, so an extra promoter regulator or RNA sink
    # cannot be missed by selecting only the four expected reaction names.
    actual_delta, laws = {}, {}
    for reaction in model.findall('{*}listOfReactions/{*}reaction'):
        net = {}
        for side,sign in [('listOfReactants',-1),('listOfProducts',1)]:
            for term in reaction.findall('{*}'+side+'/{*}speciesReference'):
                name = term.get('species')
                if name in (ACTIVE,INACTIVE,RNA):
                    assert term.get('constant')=='true' and term.find('{*}stoichiometryMath') is None
                    net[name] = net.get(name,0)+sign*Fraction(term.get('stoichiometry','1'))
        net = {k:v for k,v in net.items() if v}
        if net:
            key = reaction.get('id')
            actual_delta[key] = net
            law = reaction.find('{*}kineticLaw')
            assert not law.findall('.//{*}localParameter') and not law.findall('.//{*}parameter')
            laws[key] = expression(law.find('{*}math')[0])
    assert actual_delta == DELTA
    u = ('power',('divide','ppERKnuc','k2812_3'),'k2812_4')
    v = ('power',('divide','pRSKnuc','k2812_5'),'k2812_6')
    hill = ('divide',('plus',u,v),('plus','1',u,v))
    assert laws == {'vGac92':('times','k2530',INACTIVE), 'vGin92':('times','k2671',ACTIVE),
                    'vTCd92':('times','k2953',RNA,'Cytoplasm'),
                    'vTC92':('times',('plus',('times','k2812_1',ACTIVE),
                               ('times','k2812_2',ACTIVE,hill)),'Cytoplasm')}
    constants = {}
    params = {p.get('id'):p for p in model.findall('{*}listOfParameters/{*}parameter')}
    for key in ('k2530','k2671','k2953',*['k2812_'+str(i) for i in range(1,7)]):
        assert params[key].get('constant')=='true'
        constants[key] = Fraction(params[key].get('value'))
        assert constants[key]>0
    assert constants['k2812_4']==constants['k2812_6']==4
    return constants


def main():
    k = audit((ROOT/SOURCE).read_bytes())
    cap = maximum_ratio(k['k2812_1'],k['k2812_2'])
    first = json.loads((ROOT/'results/gse282654_dusp6_score.json').read_bytes())
    second = json.loads((ROOT/'results/gse152409_dusp6_score.json').read_bytes())
    observations = {'GSE282654':2**first['observed_log2_EGF_over_PBS'],
                    'GSE282654_smallest_omission_fold':2**first['leave_one_per_group_range_log2']['minimum'],
                    'GSE152409_primary':second['contrasts']['primary']['fold'],
                    'GSE152409_all_nominal':second['contrasts']['all_nominal']['fold']}
    return {'source_sha256':SEAL,'checked_reactions':list(DELTA),
            'basal_coefficient_exact':str(k['k2812_1']),'inducible_coefficient_exact':str(k['k2812_2']),
            'matched_RNA_ceiling_exact':str(cap),'matched_RNA_ceiling':float(cap),
            'observed_fold_changes':observations,
            'observations_above_model_ceiling':{key:x>float(cap) for key,x in observations.items()},
            'assumptions':'Same starting positive RNA and promoter state, native shared promoter switching and RNA loss, relative assay follows modeled RNA; arbitrary finite signaling input histories.',
            'conclusion':'The ceiling follows from the native expression equations. Measurements test their compatibility with the observer; this is not a confidence interval or an inferred rate.'}


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
