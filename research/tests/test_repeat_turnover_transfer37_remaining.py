import numpy as np
import pytest
from repeat_turnover_transfer37_remaining import historical_columns


def test_history_parity_uses_the_two_different_budget_specific_public_identifiers():
    source=np.array([[.3,.5,.7],[.1,.2,.4]])
    names=['residual/mean','direct/median','direct/mean']
    np.testing.assert_equal(historical_columns(names,source,'peptide',2),[[.7,.5],[.4,.2]])
    names=['full/'+n for n in names]
    np.testing.assert_equal(historical_columns(names,source,'lower',1),[[.7,.5]])
    with pytest.raises(ValueError):historical_columns(names,source,'peptide',1)


def test_original_kumo_files_and_crossfit_receiving_order(tmp_path):
    from repeat_turnover_transfer37_remaining import bank_path, check_calibration
    engine='kumo_large'
    assert bank_path(tmp_path,'design',engine)==tmp_path/'public/design_kumo_large.npz'
    assert bank_path(tmp_path,'design','tabdpt')==tmp_path/'design_forecast.npz'
    held=np.array(['P2','P1','P3'])
    pieces=[(np.array(['P1','P2']),np.array([.3,1.1])),(np.array(['P3']),np.array([-.2]))]
    check_calibration(held,np.array([1.,.3,0.]),pieces)
    with pytest.raises(ValueError):check_calibration(held,np.array([1.,.3,0.]),pieces+pieces[:1])
    with pytest.raises(AssertionError):check_calibration(held,np.array([1.,.4,0.]),pieces)
