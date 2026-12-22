from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fit_flat_rna_precursor import effective_turnover, forced_mature, select_strength


def test_linear_precursor_has_closed_form_mature_step_response():
    minutes = np.array([0.,20.,40.,60.,120.,240.,480.])
    rate = .013
    precursor = 1 + .004*minutes
    expected = 1 + .004*(minutes+np.expm1(-minutes*rate)/rate)
    assert forced_mature(minutes,precursor,rate) == pytest.approx(expected,abs=1e-12)
    with pytest.raises(ValueError):
        forced_mature(minutes,precursor,0.)


def test_turnover_requires_held_time_improvement_and_detects_a_twofold_rate_shift():
    minutes = [0,20,40,60,120,240,480]
    log_precursor = np.log2([1.,2.,3.,1.9,1.7,1.2,1.1])
    native = .009
    log_mature = np.log2(forced_mature(minutes,2**log_precursor,2*native))
    adjusted = effective_turnover(minutes,log_precursor,log_mature,native)
    assert adjusted['eligible'] and 1.6 < adjusted['multiplier'] < 2.01
    flat = effective_turnover(minutes,np.zeros(7),np.zeros(7),native)
    assert not flat['eligible'] and flat['multiplier'] == 1.


def test_amplitude_choice_keeps_parent_within_tolerance_and_prefers_smaller_tie():
    assert select_strength({.25:.102,.5:.107,.75:.101,1.:.10}) == .5
    assert select_strength({.25:.22,.5:.25,.75:.19,1.:.185}) == .75


def test_frozen_fit_export_requires_the_registered_model_digest(tmp_path,monkeypatch):
    import gzip
    from hashlib import sha256
    import json
    import fit_flat_rna_precursor as fitting

    calibration = tmp_path/'frozen.json.gz'
    predicted = {'sbml_sha256':sha256(b'<sbml/>').hexdigest(),'gains':{'X':1.},
                 'transient_gains':{'X':.5},'rate_multipliers':{'X':2.}}
    calibration.write_bytes(gzip.compress(json.dumps(predicted).encode()))
    fit_sha = sha256(calibration.read_bytes()).hexdigest()
    monkeypatch.setattr(fitting,'combined_model',lambda:('fixture',{}))
    monkeypatch.setattr(fitting,'constitutive_rates',lambda parent,genes:{'X':('vTCx',1.,.001)})
    monkeypatch.setattr(fitting,'build_candidate',lambda *args:'<sbml/>')
    assert fitting.rebuild_fit(calibration,fit_sha)=='<sbml/>'
    monkeypatch.setattr(fitting,'build_candidate',lambda *args:'different')
    with pytest.raises(ValueError,match='digest'):
        fitting.rebuild_fit(calibration,fit_sha)
