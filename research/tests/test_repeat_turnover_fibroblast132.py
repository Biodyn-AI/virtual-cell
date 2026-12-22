import xml.etree.ElementTree as ET

import numpy as np
import pytest

from repeat_turnover_fibroblast132 import copenhagen, paired_backbones, fragment_area
from repeat_turnover_fibroblast132_philadelphia_replay import FIELDS, projected_rows


def test_panorama_projects_assay_fields_and_accepts_generated_links():
    measured = {column: index for index, column in enumerate(FIELDS)}
    response = {'rows': [{**measured, '_labkeyurl_PrecursorId/PeptideId/Sequence': '/viewer'}]}
    assert projected_rows(response) == [measured]
    del response['rows'][0]['TotalAreaFragment']
    with pytest.raises(ValueError, match='TotalAreaFragment'):
        projected_rows(response)


def test_copenhagen_weights_physical_occasions_and_not_injections(tmp_path):
    p=tmp_path/'native.tsv'
    p.write_text('PG.Genes\tA1\tA2\tB1\tB2\tC1\tC2\nX\t1\t3\t3\t1\t9\t1\nX;Y\t9\t1\t9\t1\t9\t1\nY\t0\t5\t0\t5\t2\t2\n')
    roster={'T0':{'a':{'1':'A1','2':'A2'},'b':{'1':'B1','2':'B2'}},'T1':{'c':{'1':'C1','2':'C2'}}}
    obs,native=copenhagen(p,roster,['X','Y'],{'X':['X'],'Y':['Y']})
    np.testing.assert_allclose(obs,[[.5,.9],[np.nan,.5]],equal_nan=True)
    assert native['physical']==['T0','T1']


def test_fragment_area_excludes_other_harvests_ms1_and_unquantified_transitions():
    element=ET.fromstring('<precursor><transition fragment_type="precursor"><transition_results><transition_peak replicate="test" area="999"/></transition_results></transition><transition fragment_type="y"><transition_results><transition_peak replicate="other" area="900"/><transition_peak replicate="test" area="5"/></transition_results></transition><transition fragment_type="y" quantitative="false"><transition_results><transition_peak replicate="test" area="500"/></transition_results></transition></precursor>')
    assert fragment_area(element,'test')==5


def test_skyline_binary_transitions_use_the_requested_acquisition(tmp_path):
    from repeat_turnover_fibroblast132 import philadelphia_sky
    # Generated with the full ProteoWizard schema. Each acquisition includes
    # two y ions, one precursor ion and one explicitly non-quantitative y ion.
    field = 'ChbAAQXSARAKBU0AAEBACgcIAU0AAOBAChbAAQXSARAKBU0AAIA/CgcIAU0AAKBAChbAAQfSARAKBU0AAAxDCgcIAU0AAEhDChnAAQXSARAKBU0AAHpECgcIAU0AAPpE+AEB'
    sky = tmp_path / 'measurement.sky'
    sky.write_text('<document><measured_results><replicate name="earlier"/><replicate name="held"/></measured_results>'
                   '<protein name="target"><peptide sequence="AAA"><precursor charge="2">'
                   '<transition_data>'+field+'</transition_data></precursor></peptide></protein></document>')
    assert philadelphia_sky(sky,'held') == ({('AAA','AAA',2):{'light':12}},1)
    assert philadelphia_sky(sky,'earlier') == ({('AAA','AAA',2):{'light':4}},1)


def test_philadelphia_requires_both_isotopes_for_each_charge_and_unique_gene():
    peaks={('AAA','AAA',2):{'light':3,'heavy':1},('AAA','AAA',3):{'light':1,'heavy':3},('BBB','BBB',2):{'light':1},('CCC','CCC',2):{'light':2,'heavy':2}}
    obs,counts=paired_backbones(peaks,{'AAA':{'X'},'BBB':{'X'},'CCC':{'X','Y'}},['X','Y'])
    np.testing.assert_allclose(obs[:,0],[.5,np.nan],equal_nan=True)
    assert counts['unique_paired_backbones']==1
