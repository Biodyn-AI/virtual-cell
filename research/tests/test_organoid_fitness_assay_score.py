import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_fitness_assay_score import differences, directional_score


def test_split_ties_and_exclude_tied_truth():
    assert directional_score(np.array([1.,-2.,0.,3.]), np.array([0.,-1.,1.,-1.]))==.5
    y=np.array([[1.,3.],[2.,1.]])
    assert differences(y,y)['between_model_direction']==1
    assert np.isclose(differences(y,np.zeros_like(y))['between_model_direction'],.5)


def test_supplement_cannot_reorder_donors_or_genes():
    import pytest
    from organoid_fitness_assay_score import verified_axes
    a={'genes':np.array(['A','B']),'eligible':np.array([True,True]),'native':np.array(['M','N']),'mean_ids':np.array(['M','N'])}
    verified_axes(a,a)
    with pytest.raises(ValueError,match='native'):
        verified_axes(a,{**a,'native':a['native'][::-1]})
