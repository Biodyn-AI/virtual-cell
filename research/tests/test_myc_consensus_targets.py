from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_consensus_requires_both_stable_controls_and_ranks_by_weakest_effect():
    from review_myc_consensus_targets import consensus_ranks
    acute = {"up":pd.Series({"a":7., "b":2., "c":10.}), "down":pd.Series({"d":4.})}
    stable = pd.DataFrame({"vector":[3.,4.,8.,-3.], "gfp":[1.,4.,-2.,-2.]},index=list("ABCD"))
    names = pd.Series(dict(zip("abcd","ABCD",strict=True)))
    actual = consensus_ranks(acute,stable,names)
    assert actual["up"].to_dict() == {"b":2., "a":1.}
    assert actual["down"].to_dict() == {"d":2.}


def test_probe_effect_then_median_preserves_individual_signs_and_excludes_ambiguous_probes():
    from review_myc_consensus_targets import array_gene_contrasts
    signals = pd.DataFrame({"c1":[1.,1.,1.,8.], "t1":[2.,4.,3.,0.],
                            "c2":[3.,1.,1.,1.], "t2":[3.,4.,3.,0.]},index=list("1234"))
    probes = pd.Series({"1":"A","2":"A","3":"B"})
    bulk, blocks = array_gene_contrasts(signals, probes, [("c1","t1"),("c2","t2")])
    assert bulk.to_dict() == {"A":pytest.approx(1.75),"B":2.}
    assert [v["A"] for v in blocks] == [2.,1.5]


def test_feature_eligibility_requires_every_sample_in_the_matrix():
    from review_myc_consensus_targets import array_gene_contrasts
    signals = pd.DataFrame({"c1":[1.,1.], "t1":[2.,12.], "c2":[1.,4.], "t2":[3.,float("nan")]},index=["1","2"])
    probes = pd.Series({"1":"A","2":"A"})
    estimate, blocks = array_gene_contrasts(signals,probes,[("c1","t1"),("c2","t2")])
    assert estimate["A"] == 1.5
    assert blocks[0]["A"] == 1.
