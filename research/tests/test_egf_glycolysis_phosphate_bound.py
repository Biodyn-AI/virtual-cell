"""Exact stoichiometry and nonnegative-stock upper bound, no kinetics."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def proof():
    spec=importlib.util.spec_from_file_location('phosphate',ROOT/'scripts/egf_glycolysis_phosphate_bound.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_exact_conservation_and_forcing_certificate(proof):
    sys.path.insert(0,str(ROOT/'src'))
    from vhcell import glycolysis_minute_reference_v1 as core
    certificate=proof.verify_stoichiometry(core,core.nominal_parameters())
    assert certificate['zero_capacity_exceptions']=={'NDPK':-1,'CK':-1}
    assert certificate['DUSP6_exchangeable_P_per_chain']==-2
    assert certificate['adenylate_row_zero'] is True
    p=core.nominal_parameters();p['CK_Vmax']=1.
    with pytest.raises(ValueError):proof.verify_stoichiometry(core,p)
    rows=[list(row) for row in core.STOICHIOMETRY]
    rows[core.STATE_NAMES.index('F16BP')][core.RATE_NAMES.index('ALDO')]=0
    broken=SimpleNamespace(STATE_NAMES=core.STATE_NAMES,RATE_NAMES=core.RATE_NAMES,STOICHIOMETRY=rows)
    with pytest.raises(ValueError):proof.verify_stoichiometry(broken,core.nominal_parameters())


def test_bound_and_inverse_use_initial_pool_not_fitted_outcome(proof):
    initial={'ATP':1.,'ADP':1.,'AMP':1.,'F16BP':2.,'Phosphate':3.}
    b=proof.bound(initial,control_F16BP=2.,observed_fold=3.)
    # P=13,A=3; at least A phosphoryl units remain in adenylates.
    assert b['exchangeable_P_M']==13.
    assert b['maximum_F16BP_M']==5.
    assert b['maximum_concentration_fold']==2.5
    assert b['minimum_exchangeable_P_for_observed_M']==15.
    assert b['minimum_additional_exchangeable_P_M']==2.
    assert b['maximum_compatible_control_F16BP_M']==pytest.approx(5/3)
    assert b['minimum_volume_per_protein_factor']==pytest.approx(1.2)


def test_bound_rejects_nonpositive_reference_and_negative_stock(proof):
    for state,control,fold in [({'ATP':-1.},1.,1.),({'ATP':1.},0.,1.),({'ATP':1.},1.,0.)]:
        with pytest.raises(ValueError):proof.bound(state,control,fold)
