"""Boundary diagnostics distinguish inward flow, outward flow and undefined laws."""
import copy
import xml.etree.ElementTree as ET

from vhcell.rbc_boundary_faces import audit_initial_boundary_faces


def toy(law, *, volume=1):
    return {'species':{'A':{'initial':1.,'volume':volume},
                       'B':{'initial':1.,'volume':volume}},
        'boundary':[], 'dynamic':['A','B'], 'compartments':{}, 'parameters':{},
        'reactions':['transfer'], 'stoichiometry':{'transfer':{'A':-1.,'B':1.}},
        'laws':{'transfer':(ET.fromstring(law),{})}}


def test_substrate_limited_and_reversible_transfer_points_inward():
    for law in ['<math><ci>A</ci></math>',
                '<math><apply><minus/><ci>A</ci><ci>B</ci></apply></math>']:
        report=audit_initial_boundary_faces(toy(law))
        assert report['outward_cases']==[] and report['undefined_cases']==[]
        assert report['faces_checked']==2


def test_constant_sink_is_an_outward_case_with_volume_division():
    report=audit_initial_boundary_faces(toy('<math><cn>2</cn></math>',volume=2))
    assert len(report['outward_cases'])==1
    case=report['outward_cases'][0]
    assert case['zero_species']=='A' and case['derivative']==-1.
    assert case['rate_contributions']=={'transfer':-1.}
    assert case['negative_margin_exceeds_replay_scale']


def test_undefined_boundary_is_reported_without_clipping_or_inventing_a_rate():
    report=audit_initial_boundary_faces(toy('<math><apply><divide/><cn>1</cn><ci>A</ci></apply></math>'))
    assert report['outward_cases']==[]
    assert report['undefined_cases'][0]['zero_species']=='A'


def test_source_initials_and_fixed_species_are_preserved():
    model=toy('<math><cn>2</cn></math>');model['boundary']=['A'];model['dynamic']=['B']
    before=copy.deepcopy(model['species'])
    report=audit_initial_boundary_faces(model)
    assert report['faces_checked']==1 and report['outward_cases']==[]
    assert model['species']==before
