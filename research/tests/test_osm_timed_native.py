from pathlib import Path
import sys

import libsbml
import numpy as np
import roadrunner

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from simulate_osm_egf_timed_cell import joint_change


def test_joint_signal_logic_preserves_singles_and_saturates_agreement():
    doc=libsbml.SBMLDocument(3,2)
    model=doc.createModel()
    model.setId("test_switch")
    for name in ("o","e","readout"):
        p=model.createParameter()
        p.setId(name)
        p.setValue(0)
        p.setConstant(name!="readout")
    rule=model.createAssignmentRule()
    rule.setVariable("readout")
    rule.setMath(libsbml.parseL3Formula(joint_change(2,3,"o","e")+"+"+joint_change(-1,2,"o","e")))
    cell=roadrunner.RoadRunner(libsbml.writeSBMLToString(doc))
    for o,e,wanted in ((0,0,0),(1,0,1),(0,1,5),(1,1,4)):
        cell["o"]=o
        cell["e"]=e
        assert np.isclose(cell["readout"],wanted)


def test_rna_contrast_uses_its_own_ligand_arms_and_query_clock():
    from score_osm_egf_timed_cell import rna_contrasts
    cell=dict(minutes=[0,60,1440],arms={arm:dict(rna_nM={"G":[4,2,level]}) for arm,level in
                                        (("PBS",2),("EGF",4),("OSM",8),("EGF_OSM",16))})
    values=rna_contrasts(cell,1440)
    assert values["OSM_vs_EGF"]["G"]==[1.]
    assert values["EGF_OSM_vs_EGF"]["G"]==[2.]
    assert values["OSM_vs_PBS"]["G"]==[2.]
