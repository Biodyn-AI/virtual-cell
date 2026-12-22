from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_two_collection_identity_and_gate_remains_distinct_from_ribosome_availability():
    from glucose_yap_rna_transfer import development
    row = {"transcriptID":"NM_34", "genesym":"X"}
    for rep,t in (("b2",12),("b3",10)):
        row[f"EtOH_Ctrl_04hr.rna.{rep}"] = 24
        row[f"EtOH_NoG_04hr.rna.{rep}"] = t
        row[f"EtOH_Ctrl_04hr.ribo.{rep}"] = 0
        row[f"EtOH_NoG_04hr.ribo.{rep}"] = 0
    output = development([row], "NM_34.3")
    assert output["eligible"] and output["stable"] and not output["joint_assay"]["positive"]
    assert output["frozen"]["half_replicated"] == pytest.approx(-.565758601)
    row["EtOH_NoG_04hr.rna.b3"] = 27
    assert development([row], "NM_34.3")["frozen"]["half_replicated"] == 0
    assert not development([row,dict(row,transcriptID="NM_35")],"NM_36")["eligible"]


def test_median_of_mean_probe_differences_and_each_collection_remain_auditable():
    from glucose_yap_rna_transfer import chip_contrast
    signals={"p1":[1,2,3,4,2,4,6,8],"p2":[2,2,2,2,1,2,3,4]}
    read = chip_contrast(["p1","p2"],signals,4)
    assert read["replicate_log2"] == [0.,1.,2.,3.]
    assert read["mean_log2"] == 1.5
    assert read["omitted_log2"] == pytest.approx([2.,5/3,4/3,1.])
