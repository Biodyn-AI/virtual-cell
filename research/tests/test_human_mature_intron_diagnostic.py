from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from review_human_mature_introns import paired_features, group_summary


def test_spikes_cancel_in_within_library_density_change():
    samples=[dict(spike_ng_each=mass,nMap_IVT_AGP23=n,nMap_IVT_OBF5=2*n)
             for mass,n in [(1,100),(1,200),(.25,25),(.25,50)]]
    features=paired_features([100,200,125,250],[100,200,50,100],samples)
    assert features["density_fraction_by_replicate"]==pytest.approx([.4,.4])
    group=group_summary({"G":features},["G"],10)
    for spike in ("nMap_IVT_AGP23","nMap_IVT_OBF5"):
        assert group["replicates"][spike][0]["exon_nondeclining_intron_declining"]==1
    assert group["all_four_spike_replicate_intron_declines"]==1
    assert group_summary({"G":features},["G"],51)["n"]==0
