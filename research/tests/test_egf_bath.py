import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_egf_withdrawal_rna import change_bath, zero_bath_rates


class BathTest(unittest.TestCase):
    def test_exchange_changes_free_ligands_only(self):
        before=np.array([12.,5.,3.,9.])
        after=change_bath(before,[0,2],0.)
        np.testing.assert_array_equal(before,[12.,5.,3.,9.])
        np.testing.assert_array_equal(after,[0.,5.,860.,9.])

    def test_reservoir_preserves_intracellular_derivatives(self):
        rates=zero_bath_rates(np.array([1.,2.,3.,4.]),[0,2])
        np.testing.assert_array_equal(rates,[0.,2.,0.,4.])
