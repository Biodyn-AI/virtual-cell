from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_equal_probe_weight_and_mean_across_cultures_before_median_across_probes():
    from score_tgfb_berkeley_eight_day import observed
    probes={"X":{"201_at":np.array([1.,1.,4.,8.]),"202_s_at":np.array([2.,2.,2.,2.])},
            "Y":{"203_at":np.array([2.,2.,4.,6.])}}
    assert observed(probes,[0,1],[2,3])=={"X":2.5,"Y":3.}
    assert observed(probes,[0,1],[2,3],unique_only=True)=={"X":5.,"Y":3.}


def test_model_panel_error_and_point_zero_five_bound():
    from score_tgfb_berkeley_eight_day import summarize
    models={"A":{"constant":0.,"revised":1.},"B":{"constant":0.,"revised":-.5}}
    row=summarize({"A":2.,"B":0.},models,["A","B","C"])
    assert row['n']==2
    assert row['mae']=={'constant':1.,'revised':.75}
    assert row['won_by_more_than_005']['revised']==['A']
