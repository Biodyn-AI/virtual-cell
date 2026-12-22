"""Study 656. No assay values enter classes and channel labels."""
import numpy as np
import pytest

from scripts import systems_site_reference as ref


@pytest.mark.parametrize("operation,aa,classes,value", [
    (1,"Y","2.7.10.2",1), (1,"T","2.7.10.2",-1), (1,"Y","2.7.11.24",-1),
    (1,"Y","2.7.11.24; 2.7.12.2",1), (1,"S","2.7.12.1",1), (1,"Y","",0),
    (-1,"Y","2.7.10.2",0), (-1,"T","3.1.3.48",-1),(-1,"S","3.1.3.16; 3.1.3.48",1),
    (-1,"Y","3.1.3.480",0),(1,"Y","2.7.100.2",0)])
def test_class_uses_only_operation_residue_and_ec(operation,aa,classes,value):
    assert ref.match_class(operation,aa,classes)==value


def test_masks_separate_unknowns_and_phosphatases():
    graph=dict(site=np.array([0,1,1]),residue=np.array(["S","Y"]),operation=np.array([-1,1,1]),
               enzyme_gene=np.array([1,0,2]),enzyme_accession=np.array(["B","A","C"]))
    p=ref.annotate(graph,{"A":"2.7.11.24","B":"3.1.3.48"})
    assert p["compatibility"].tolist()==[-1,-1,0]
    assert p["kinase_compatible"].tolist()==[True,False,True]
    assert p["compatible"].tolist()==[False,False,True]
    assert not p["strict"].any()


def test_exposure_is_gene_level_and_prior_in_other_experiment():
    channel=ref.channel(2,"EGFR","EGFR_Y100", "AScore60")
    assert channel["prior_gene"] and not channel["prior_time_target"]
    assert channel["site2"]==-1
    assert ref.channel(0,"MYC","MYC_S62","AScore19")["prior_time_target"]
    d=ref.channel(1,"MET","P-Met_pY1234_Y1235","exposed",4)
    assert d["prior_gene"] and d["site2"]==4
    x=ref.channel(0,"W","W_T1","AScore19")
    assert not x["prior_gene"] and x["site1"]==0
