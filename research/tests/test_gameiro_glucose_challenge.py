from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from forecast_gameiro_glucose import glucose_boundary


def test_external_starvation_preserves_intracellular_glucose_and_nucleotide_stocks():
    native=np.array([.025,.004,.001,.002,.007])
    names=["Glucose_media","Glucose","ATP","NTP","G6P"]
    starved=glucose_boundary(native,names,0.)
    assert starved.tolist()==[0.,.004,.001,.002,.007] and native[0]==.025
    with pytest.raises(ValueError):
        glucose_boundary(native,names,-.01)


def test_readout_separates_relative_occupancy_from_rna_and_keeps_replicates():
    from score_gameiro_glucose import measured
    columns={}
    for label in ("b2","b3"):
        for assay,control,treated in (("rna",12,24),("ribo",30,15)):
            columns[f"EtOH_Ctrl_04hr.{assay}.{label}"]=str(control)
            columns[f"EtOH_NoG_04hr.{assay}.{label}"]=str(treated)
    row=measured(columns)
    assert row["eligible"] and row["mean_log2"]=={"RNA":1.,"occupancy":-1.,"relative_TE":-2.}
    columns["EtOH_NoG_04hr.ribo.b3"]="0"
    assert not measured(columns)["eligible"]


def test_rejected_trial_is_separate_from_last_accepted_currency_state():
    from diagnose_gameiro_glucose_domain import rejected_trial
    from scipy.integrate._ivp.bdf import BDF
    accepted={"ATP":.004,"NTP":.003,"Glucose":.005}
    names=list(accepted)
    def _step_impl(self):
        try:
            return reduced(1.1,[.006,-.001,.002])
        except ValueError as exc:
            return rejected_trial(exc)
    def reduced(minute,values):
        active=list(range(len(names)))
        state=list(values)
        raise ValueError("state.NTP: outside declared nonnegative/positive domain")
    solver=object.__new__(BDF)
    solver.t=1.
    solver.y=list(accepted.values())
    observed=_step_impl(solver)
    assert observed["last_accepted_minute"]==1. and observed["rejected_trial_minute"]==1.1
    assert observed["last_accepted_M"]==accepted
    assert observed["rejected_trial_M"]["NTP"]==-.001


def test_forward_metabolic_jacobian_stays_inside_domain_and_matches_derivatives():
    from diagnose_gameiro_glucose_domain import bounded_jacobian
    def kinetics(t, stocks):
        assert (stocks >= 0).all()
        a, b, meter = stocks
        return np.array([a*b+2*a, b*b, 3*b+4*a])
    x = np.array([0., .005, 1e-17])
    jac = bounded_jacobian(kinetics, np.array([1e-4,1e-4,1e-26]))
    assert np.allclose(jac(0., x), [[2.005,0.,0.],[0.,.010,0.],[4.,3.,0.]],atol=3e-6)
    assert x.tolist() == [0.,.005,1e-17]


def test_cumulative_time_points_require_rebound_if_control_is_nearly_constant():
    from review_gameiro_labeling import interval_ratio
    assert interval_ratio(4.,6.,.70,.90) == pytest.approx(1.3)
    assert interval_ratio(4.,6.,1.,1.) == pytest.approx(1.)
    with pytest.raises(ValueError):
        interval_ratio(4.,4.,.70,.90)


def test_log_metabolite_coordinate_reconstructs_concentration_and_conserves_flow():
    from vhcell.finite_metabolic_solver import solve_zero_glucose
    def loss(t, levels):
        internal, product = levels
        assert internal > 0
        return np.array([-internal, internal])
    from scipy.integrate import solve_ivp
    solution = solve_zero_glucose(loss, (0.,60.), np.array([.01,0.]), glucose_index=0,
                                  solver=solve_ivp, method="BDF", dense_output=True,rtol=1e-10,atol=np.array([1e-13,1e-13]))
    trajectory = solution.sol([0.,10.,50.,60.])
    assert solution.success and np.all(trajectory[0] > 0.)
    assert np.allclose(trajectory[0], .01*np.exp(-np.array([0.,10.,50.,60.])), atol=0, rtol=3e-7)
    assert np.max(abs(trajectory.sum(axis=0)-.01))<1e-9
