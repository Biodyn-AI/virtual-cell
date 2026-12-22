import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pytest
from predict_pancrispr_library_route import route_existing


def test_library_routes_when_donor_and_component_axes_are_permuted():
    bank=np.array([[[1.,2.],[3.,4.],[5.,6.]],[[7.,8.],[9.,10.],[11.,12.]]])
    labels=np.array(['Humagne-CD','Avana','Humagne-CD']);names=['symmetric_unrestricted_fitted','project__both_shifts']
    pred,rule=route_existing(labels,names,bank)
    np.testing.assert_array_equal(pred,[[1.,2.],[9.,10.],[5.,6.]])
    assert list(rule)==[names[0],names[1],names[0]]
    with pytest.raises(ValueError,match='Unknown library'):
        route_existing(['unknown'],names,bank[:,:1])
