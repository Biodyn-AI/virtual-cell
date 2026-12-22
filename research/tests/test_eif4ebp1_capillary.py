from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_eif4ebp1_capillary import abundances


def test_volume_weighted_phosphoprotein_is_a_fraction_of_all_moieties():
    states = np.array([[1.,2.],[2.,3.],[3.,2.]])
    pools = {'EIF4EBP1':[(0,2.),(1,3.),(2,4.)]}
    observed = abundances(states,pools,1)
    assert observed['total_nmol']==[20.,21.]
    assert observed['phosphorylated_nmol']==[6.,9.]
    assert observed['phosphorylated_fraction']==pytest.approx([.3,9/21])
    with pytest.raises(ValueError,match='phosphorylated'):
        abundances(states,pools,4)
