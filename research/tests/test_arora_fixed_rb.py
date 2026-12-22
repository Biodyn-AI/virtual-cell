from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import numpy as np
import pytest

from arora_fixed_rb import bootstrap_gains, paired_inputs, state_reference


def test_landmark_inputs_only_use_age_current_and_prior():
    rows = [dict(id="low/x", group="low", age=6, cdk2=1.1, cdk2_prior=.4, event=True, end_hours=8),
            dict(id="low/y", group="low", age=12, cdk2=1.2, cdk2_prior=None, event=False, end_hours=24)]
    selected, unseen = paired_inputs(rows)
    assert [r["id"] for r in selected] == ["low/x"]
    assert unseen == [dict(age=6, cdk2=1.1, prior_cdk2=.4, hour=0, active=False)]
    assert paired_inputs([dict(r,event=not r["event"],end_hours=48) for r in rows])[1] == unseen


def test_state_reference_checks_genotype_and_both_concentrations():
    from rb_conditioned import PARENT
    baseline = dict(parent_model_sha256=PARENT,p21_knockout=False,hours=[0],
                    arms={"DMSO":{"pRBpp":[.12],"pRBp":[1.]}})
    assert state_reference(baseline,[.12,1.]) == (.12,1.)
    with pytest.raises(ValueError):
        state_reference(dict(baseline,p21_knockout=True),[.12,1.])
    with pytest.raises(ValueError):
        state_reference(baseline,[.12,1.1])


def test_cluster_resampling_repeats_visits_together_and_preserves_strata():
    groups=np.array(["inc","inc","low","low"])
    ids=np.array(["inc/a","inc/a","low/x","low/y"])
    labels=np.array([0,1,0,1])
    base=np.array([.1,.7,.4,.6])
    candidate=np.array([.2,.6,.3,.7])
    draws=bootstrap_gains(groups,ids,labels,{"base":base,"native":candidate},"native")
    expected=(np.square(base-labels)-np.square(candidate-labels)).mean()
    assert draws["base"]["gain"] == pytest.approx(expected)
    # Both low identities contribute the same improvement, so their resampling
    # leaves the difference unchanged. The inc identity always retains its two visits.
    assert draws["base"]["ci95"] == pytest.approx([expected,expected])
    assert draws["native"] == {"gain":0.0,"ci95":[0.0,0.0]}
