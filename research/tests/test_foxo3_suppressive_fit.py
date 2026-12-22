from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_flat_rna_transient import Endpoint
from fit_foxo3_suppression import suppressive_gains, study_error


def test_fit_constrains_synthesis_sign_and_reproduces_separate_sustained_anchor():
    late = Endpoint(0.,np.ones(1),np.ones(1),np.zeros(1)),1.
    early = Endpoint(0.,np.ones(1),np.zeros(1),np.ones(1)),1.
    b,c = suppressive_gains(.25,late,{'one':([early],[-.3]),'two':([early],[-.5])})
    assert b/np.log(2)==pytest.approx(.25)
    assert -.4 < c/np.log(2) < -.39
    assert suppressive_gains(.25,late,{'one':([early],[.4])})[1]==0.


def test_comparators_evaluate_original_held_time_and_only_prior_persistence():
    held = {'minutes':[0,20,40,60,120], 'observed':[0.,.2,-.1,-.3,-.4]}
    others = [{'minutes':[0,30,90,120],'observed':[0.,-.1,-.3,-.4]}]
    errors = study_error(held,others,[-.1,-.3,-.4],[0.,0.,0.])
    assert errors['candidate']==0.
    assert errors['persistence']==pytest.approx((.3+.2+.1)/3)
    assert errors['constant']==pytest.approx(.8/3)


def test_effective_bound_uses_only_training_cohorts_and_clips_extreme_clearance():
    from fit_foxo3_suppression import turnover_factor
    evidence={'native_minutes':143.,'cohorts':{'fast':{'excess_log2':.12,'largest_compatible_half_life_min':90.},
                                               'slow':{'excess_log2':.101,'largest_compatible_half_life_min':115.},
                                               'weak':{'excess_log2':.099,'largest_compatible_half_life_min':10.},
                                               'unreplicated':None}}
    assert turnover_factor(evidence,['slow','weak'])==pytest.approx(143/115)
    assert turnover_factor(evidence,['weak','unreplicated'])==1.
    assert turnover_factor(evidence,['fast','slow'])==pytest.approx(143/90)
    evidence['cohorts']['fast']['largest_compatible_half_life_min']=11.
    assert turnover_factor(evidence,['fast'])==2.


def test_external_borrowed_curve_keeps_per_time_donor_coverage():
    from register_foxo3_turnover import empirical_external
    trials={'short':{'registered_minutes':[0,30,120],'registered_log2':[0.,-.3,-.6]},
            'long':{'registered_minutes':[0,30,180],'registered_log2':[0.,-.1,-.45]}}
    comparison=empirical_external(trials,[0,30,180])
    assert comparison['mean_log2']==pytest.approx([0.,-.2,-.45])
    assert comparison['contributors'][-1]==['long']


def test_refining_survival_panels_preserves_units_and_boundaries():
    from fit_foxo3_suppression import survival_grid
    from fit_flat_rna_transient import quadrature_grid
    original,weights=quadrature_grid(90)
    a,w=survival_grid(90,1)
    assert np.array_equal(a,original) and np.array_equal(w,weights)
    a,w=survival_grid(90,4)
    assert len(a)>len(original) and np.all(np.diff(a)>0) and 0<a[0]<a[-1]<5400
    assert w.sum()==pytest.approx(5400.)
    assert (w @ a**3)==pytest.approx(5400**4/4)
