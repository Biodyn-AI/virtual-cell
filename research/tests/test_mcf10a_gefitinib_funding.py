from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_mcf10a_gefitinib import restart_ledger,mix_arms,validate_exposure


def test_finite_restart_retains_every_stock_and_restarts_chain_counters():
    prepared=np.arange(37,dtype=float)
    carried=restart_ledger(prepared)
    np.testing.assert_array_equal(carried[:28],prepared[:28])
    assert carried.shape==(29,) and carried[28]==0 and prepared[28]==28


def test_bulk_rna_and_currency_use_linear_molecule_amounts():
    a=np.array([1.,8.]);b=np.array([1.,2.])
    np.testing.assert_allclose(mix_arms(a,b,.5),[1,5])
    assert mix_arms(a,b,0.)[1]==8
    for args in [([-1.],[0,180]),([.1],[1,180]),([.1],[0,1500]),([1.,1.],[0,1440])]:
        with pytest.raises(ValueError):
            validate_exposure(*args)
