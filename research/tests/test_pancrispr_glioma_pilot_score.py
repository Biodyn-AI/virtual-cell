import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from pancrispr_glioma_pilot_score import evaluate


def test_complete_model_wins_the_locked_donor_comparison():
    rng=np.random.default_rng(133)
    truth=rng.normal(size=(8,105))
    forecasts={'project':truth.copy(),'static':np.tile(truth.mean(0),(8,1))}
    truth[0,2]=np.nan
    score=evaluate(truth,forecasts,np.array(['A']*8))
    assert score['methods']['project']['mae']==0
    assert score['methods']['project']['top100_recall']==1
    assert score['methods']['project']['donor_swaps']['raw']['gain']>0
    assert score['methods']['static']['donor_swaps']['standardized']['p_one_sided']==1
