import numpy as np
from repeat_p53_radiation_score import summarize, unavailable


def test_reselects_rival_per_preparation_and_preserves_no_replication():
    groups=np.array([[1.,0.,3.],[1.,2.,0.]])
    report=summarize(["candidate","left","right"],"candidate",groups,groups,np.arange(2))
    assert report["reselected_95"][0]<0
    assert report["rank"]==1 and report["normalized"]==1.
    single=summarize(["candidate","left","right"],"candidate",groups[:1],groups[:1],np.arange(1))
    assert single["reselected_95"] is None


def test_empty_native_acquisition_keeps_comparators_and_undefined_rank():
    summary=unavailable(["candidate","competitor"],["one"])
    assert summary["rank"] is None
    assert summary["methods"]["candidate"]["by_group"]==[None]
