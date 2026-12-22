from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from superiority_protein_gluc import target_weights


def test_protein_weights_use_history_and_stay_on_simplex():
    rng=np.random.default_rng(42)
    y=rng.normal(size=(90,2))
    predictions=np.stack([y+np.c_[np.zeros(90),rng.normal(size=90)],y+np.c_[rng.normal(size=90),np.zeros(90)]])
    pooled,weights,_=target_weights(predictions,y)
    # The explicit 80-case prior can dominate a 90-case experiment. Evidence
    # must move the exact component upward relative to its own pooled weight.
    assert weights[0,0]>pooled[0] and weights[1,1]>pooled[1]
    np.testing.assert_allclose(weights.sum(0),1)
    assert np.all(weights>=0)
