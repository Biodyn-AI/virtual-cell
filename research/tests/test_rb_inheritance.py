from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_newborn_reset_conserves_total_rb_and_releases_bound_e2f():
    from rb_inheritance_native import newborn
    names=["E2F","pRB","pRBp","pRBpp","pRBc1","pRBc2","other"]
    previous=np.array([2.,6.,3.,4.,8.,5.,74.])
    daughter=newborn(names,previous)
    assert list(daughter)==[15.,26.,0,0,0,0,74.]
    assert previous[0]==2.


def test_risk_signal_has_no_future_or_maternal_imputation_effect():
    from rb_inheritance_native import inherited_signal
    r={"mother_hours":[10,20,30],"age_hours":[0,6,12,18,24,30],
       "active_rb":[[1.,1.,1.,1.,1.,1.],[2.,2.,2.,2.,2.,2.],[4.,4.,4.,4.,4.,1000.]]}
    assert inherited_signal(r,10,12,True)==pytest.approx(1.)
    assert inherited_signal(r,20,30,False)==pytest.approx(0.)
    assert inherited_signal(r,30,24,True)==pytest.approx(-1.)


def test_empirical_methods_do_not_depend_on_receiver_labels():
    from rb_inheritance_transfer import empirical
    donor=[{"age":6,"mother_hours":8.,"field":"a","split":False},
           {"age":18,"mother_hours":20.,"field":"b","split":True}]
    receiver=[{**donor[0],"split":True},{**donor[0],"split":False}]
    for predictions in empirical(donor,receiver).values():
        assert predictions[0]==predictions[1]
