import gzip
import pytest
from repeat_drug_interval_projection import selected_wells


def test_only_permitted_drug_wells_are_read_and_replicates_are_retained(tmp_path):
    p=tmp_path/"raw.csv.gz"
    with gzip.open(p,"wt") as f:
        f.write("family,drug,dose,viability\na,z,1,1.1\na,z,4,DO_NOT_DECODE\na,z,1,.9\nb,z,1,NOT_FOR_THIS_COHORT\n")
    assert selected_wells(p,{("a","z",1.)})=={("a","z",1.):[.9,1.1]}
    with pytest.raises(ValueError):
        selected_wells(p,{("a","z",4.)})
