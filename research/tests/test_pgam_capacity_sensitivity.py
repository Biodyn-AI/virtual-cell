import math
from pathlib import Path
import runpy
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell import glycolysis_minute_reference_v1 as core

runner = runpy.run_path(str(ROOT/'scripts/pgam_capacity_sensitivity.py'))


@pytest.mark.parametrize('reverse',[False,True])
def test_capacity_scales_only_net_mutase_at_fixed_state(reverse):
    state = core.nominal_initial_state()
    state.update(ThreePG=1e-3,TwoPG=2e-3 if reverse else 1e-6)
    original = core.nominal_parameters()
    modified = runner['capacity_step'](original,4.)
    assert {k for k in original if modified[k]!=original[k]} == {'PGM_Vmax'}
    assert original['PGM_Vmax']==3000
    a,b = (core.rates(state,p) for p in (original,modified))
    assert math.copysign(1,a['PGM'])==(-1 if reverse else 1)
    assert b['PGM']==pytest.approx(4*a['PGM'])
    assert all(b[k]==a[k] for k in a if k!='PGM')


def test_tested_multipliers_and_stoichiometry():
    runner['check_stoichiometry'](core)
    with pytest.raises(ValueError):
        runner['capacity_step'](core.nominal_parameters(),1.5)


def test_conditional_direction_resolves_only_above_numeric_spread():
    classify = runner['direction']
    assert classify(1.,1.)=='unresolved'
    assert classify(1.5,1.5+1e-12)=='up'
    assert classify(.5,.49)=='down'
    assert classify(1.-1e-10,1.+1e-10)=='unresolved'
