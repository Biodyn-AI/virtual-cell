from xml.etree import ElementTree as ET
import pytest
from repeat_p27_kinetics import disable_fast_p27_clearance


def test_changes_only_registered_phosphorylated_skp2_fluxes():
    root=ET.Element('sbml');parameter=ET.SubElement(root,'parameter',id='kDeCDKN1B_2',value='3e-14')
    control=ET.SubElement(root,'parameter',id='kDeCDKN1B_1',value='2e-6')
    for num in (528,623,624,625,662,663):
        reaction=ET.SubElement(root,'reaction',id=f'R{num}')
        reactants=ET.SubElement(reaction,'listOfReactants')
        ET.SubElement(reactants,'speciesReference',species='_Nuc__SKP2')
        ET.SubElement(reactants,'speciesReference',species='_Nuc__CDKN1B_CCNE_A_Thr187p_')
        ET.SubElement(reaction,'ci').text='kDeCDKN1B_2'
    changed,ids=disable_fast_p27_clearance(ET.tostring(root))
    assert len(ids)==6 and ET.fromstring(changed).find('parameter').get('value')=='0'
    assert ET.fromstring(changed).findall('parameter')[1].get('value')==control.get('value')
    assert parameter.get('value')=='3e-14'
    root.remove(root.findall('reaction')[-1])
    with pytest.raises(ValueError):disable_fast_p27_clearance(ET.tostring(root))
