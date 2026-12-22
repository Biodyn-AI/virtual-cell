"""Manufactured continuous inputs for the candidate; no expression data."""
import math
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.dusp6_memory import Dusp6Memory


@pytest.fixture
def model():
    return Dusp6Memory(gain_per_source_second=.3,tau_seconds=60.,resting_H=.1)


def test_resting_input_reproduces_native_birth_and_fixed_point(model):
    p,k,b,g=.02,.1,.007,.1
    m=p*(b+g*.1)/k
    assert model.rhs((0.,m),.1,p,b,g,k)==pytest.approx((0.,0.),abs=1e-16)
    times=np.arange(0.,121.,10.)
    x,rna=model.replay(times,np.full(len(times),.1),p,m,b,g,k).T
    assert x==pytest.approx(np.zeros_like(x))
    assert rna==pytest.approx(np.full_like(rna,m))


def test_step_drives_delayed_activity_and_zero_gain_removes_its_effect(model):
    times=np.arange(0.,241.,5.)
    h=.2
    x,rna=model.replay(times,np.full(len(times),h),.01,.001,.01,.1,.05).T
    assert x==pytest.approx(.5*(1-np.exp(-times/60.)),abs=1e-12)
    assert rna[-1]>rna[0] and x[0]==0
    dx,dm=model.rhs((.5,.01),.2,.01,.01,.1,.05)
    assert (dx,dm)==pytest.approx((0.,.01*(.01+.01+.3*.5)-.05*.01))
    ablated=Dusp6Memory(0.,60.,.1).replay(times,np.full(len(times),h),.01,.001,.01,.1,.05)
    assert ablated[-1,1]<rna[-1]


def test_withdrawal_leaves_finite_memory(model):
    dx,dm=model.rhs((.4,.01),.0,.01,.01,.1,.05)
    assert dx==pytest.approx(-.4/60.)
    assert dm==pytest.approx(.01*(.01+.3*.4)-.05*.01)


@pytest.mark.parametrize('args',[(1.,0.,.1),(-1.,3.,.1),(1.,3.,0.),(1.,3.,math.nan)])
def test_invalid_parameters_rejected(args):
    with pytest.raises(ValueError):
        Dusp6Memory(*args)


def test_study_contrasts_use_named_points_and_correct_denominators():
    fit=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/fit_dusp6_memory.py'))
    t=np.array([0.,20.,40.,60.,120.,240.,480.,1440.])*60
    grid={3.12:(t,None,np.array([2.,4.,999.,8.,999.,16.,999.,999.])),
          1.56:(t,None,np.array([2.]*7+[20.])),0.:(t,None,np.array([2.]*7+[4.]))}
    assert fit['observations'](grid,fit['TRAIN'])==pytest.approx([2.,4.,8.,5.])
