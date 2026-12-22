import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from rank_pancrispr_rare_effects import rank


def test_target_uncertainty_can_reverse_raw_rank_and_axes_can_be_reordered():
    genes=np.array(['a','b','c'])
    params=dict(genes=genes,prevalence=np.array([.01,.02,.8]),libraries=np.array(['A']),sd=np.array([[.03,.3,.1]]))
    query=dict(genes=genes[::-1],effects=np.array([[-1,-.38,-.45]]),ids=np.array(['q']),library=np.array(['A']))
    scores,top=rank(params,query,.1,2)
    assert top.tolist()==[['b','a']]
    np.testing.assert_allclose(scores[0],[-.05/.03,-.12/.3,.5/.1])


def test_numeric_entrez_ids_align_with_string_representation():
    params=dict(genes=np.array(['11','22']),prevalence=np.zeros(2),libraries=np.array(['A']),sd=np.ones((1,2)))
    query=dict(genes=np.array([22,11]),effects=np.array([[-.1,-.8]]),ids=np.array(['q']),library=np.array(['A']))
    scores,top=rank(params,query,.1,1)
    assert top.tolist()==[['11']]
