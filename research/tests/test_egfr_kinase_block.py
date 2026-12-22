from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate_egfr_kinase_block import adjusted_rates, sample_probe_curve


def test_only_selected_independent_constants_are_scaled_from_their_unmodified_values():
    baseline={'k1':1.,'k2':2.,'k3':3.}
    assert adjusted_rates(baseline,['k2'],.1)=={'k1':1.,'k2':.2,'k3':3.}
    assert adjusted_rates(baseline,['k2','k3'],0.)=={'k1':1.,'k2':0.,'k3':0.}
    assert baseline['k2']==2.
    for targets,residual in ((['k2','k2'],.1),(['other'],.1),(['k2'],1.1)):
        with pytest.raises(ValueError):
            adjusted_rates(baseline,targets,residual)


def test_persistent_detection_and_by_clock_sensitivity_use_within_probe_changes():
    records=[([3.,7.,8.],[.001,.002,.003]),([10.,12.,10.],[.001,.002,.2])]
    assert sample_probe_curve(records,.01,True)==[0.,4.,5.]
    assert sample_probe_curve(records,.01,False)==[0.,3.,5.]
    assert sample_probe_curve([([1.,5.],[.02,.003])],.01,True)==[None,None]
