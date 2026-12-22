"""Check source amount projection, finite currency balance and DUSP6 counting."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from run_dusp6_continuous_metabolism_v1 import continuous_rhs
from vhcell import glycolysis_minute_reference_v1 as core
from simulate_ieg_translation_metabolism import finite_rhs

NAMES = [*core.STATE_NAMES, 'PPi_accounting', 'DUSP6_meter', 'FOS_meter', 'MYC_meter']
LENGTHS = {'DUSP6':381, 'FOS':380, 'MYC':454}
VOLUME = 5.25e-12


def test_complete_reactions_debit_and_credit_finite_pools_once():
    parameters = core.nominal_parameters()
    concentrations = np.array([0.001]*28+[0.]*3)
    genes = {'DUSP6': 2.5e-24, 'FOS': 3.1e-23, 'MYC': 1.2e-22}
    old = np.array(continuous_rhs(core, parameters, lambda _:genes['DUSP6'],
                                  volume=VOLUME)(0., concentrations[:29]))
    only = finite_rhs(parameters, lambda _:genes, VOLUME, LENGTHS, False)(0., concentrations)
    np.testing.assert_array_equal(only[:29], old)
    np.testing.assert_array_equal(only[29:], [0.,0.])
    three = finite_rhs(parameters, lambda _:genes, VOLUME, LENGTHS, True)(0., concentrations)
    extra = three - only
    charging = 60.*(380*genes['FOS'] + 454*genes['MYC'])/VOLUME
    elongation = 60.*(758*genes['FOS'] + 906*genes['MYC'])/VOLUME
    expected = {k: v for k, v in [('ATP',-charging), ('AMP',charging), ('PPi_accounting',charging),
                                    ('NTP',-elongation), ('NDP',elongation), ('Phosphate',elongation),
                                    ('FOS_meter',60*genes['FOS']), ('MYC_meter',60*genes['MYC'])]}
    for i, name in enumerate(NAMES):
        assert extra[i] == pytest.approx(expected.get(name,0.), rel=1e-6, abs=1e-25)


def test_unfunded_extra_demand_is_rejected():
    concentrations = np.array([0.001]*28+[0.]*3)
    concentrations[NAMES.index('NTP')] = 0.
    flux = lambda _: {'DUSP6':0., 'FOS':1e-23, 'MYC':0.}
    with pytest.raises(ValueError):
        finite_rhs(core.nominal_parameters(),flux,VOLUME,LENGTHS,True)(0.,concentrations)
