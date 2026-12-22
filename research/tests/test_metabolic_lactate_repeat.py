from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from metabolic_lactate_repeat import repeat_scores


def test_single_replicate_is_excluded_from_comparison_mean():
    fractions=np.array([[[1.,0.],[.6,.4],[.8,.2]]])
    p={'pred':np.array([[.9,.1]])}
    r=repeat_scores(fractions,p)
    np.testing.assert_allclose(r['same_line_other_replicates']['m3_mae'],.2)
    np.testing.assert_allclose(r['pred']['m3_mae'],1/6)
