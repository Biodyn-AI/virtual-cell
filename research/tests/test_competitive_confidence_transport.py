from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_paired_states_assign_one_group_per_target_and_preserve_exact_ties():
    from competitive_confidence_transport import contrast
    x=np.stack([np.arange(8.),-np.arange(8.)])
    high=np.arange(8)>=4
    opposing=contrast(x.mean(axis=0),high)
    assert opposing['one_sided_exact_p']==1 and opposing['two_sided_exact_p']==1
    best=contrast(x[0],high)
    assert best['permutations']==70 and np.isclose(best['one_sided_exact_p'],1/70)
    assert np.isclose(best['two_sided_exact_p'],2/70)
