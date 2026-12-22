from pathlib import Path
import numpy as np
import pytest

from scripts import systems_metabolite_context_issue as s


def test_paired_conditions_and_one_at_a_time_changes():
    inputs = s.cases(7.4,379/60,12.155,45.63)
    assert len(inputs)==13
    main = inputs["finite"]
    assert main["growth"]==.017 and main["pre"]==1080
    assert main["control"]==main["treated"]==7.4
    assert inputs["sustained"]["treated"]==45.63
    assert inputs["sustained"]["control"]==12.155
    assert inputs["fixed"]["exchange"]==(False,False)
    assert inputs["infinite"]["phi"]==0 and inputs["infinite"]["exchange"]==(True,True)
    assert inputs["lactate_only"]["exchange"]==(False,True)
    assert inputs["glucose_only"]["exchange"]==(True,False)
    assert inputs["equal_density"]["growth"]==0.


def test_deviation_limit_and_input_isolation():
    y = np.array([3.e-4,.001])
    assert s.gap(y,y) == 0.
    assert s.gap(y,y+.9e-8) < 1.
    assert s.gap(y,y+1e-6) > 1.
    for path in ("/tmp/score_only/metabolites.npz", str(s.ROOT/"results/mcf10a_egf_polar_metabolites.json"),
                 "/Volumes/EXTERNAL_USB/new-measurements.xlsx"):
        with pytest.raises(PermissionError):
            s.guard(Path("/Volumes/EXTERNAL_USB/issued"))("open",(path,"r",0))
