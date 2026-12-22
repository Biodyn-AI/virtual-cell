from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def row(age,cdk,event,field="a",time=0):
    return dict(age=age,cdk2=cdk,y=event,field=field,hour=time,active=False)


def test_donor_kernel_uses_reporter_and_ignores_held_outcome():
    from rb_cdk2_comparators import kernel
    donor=[row(12,.2,False)]*100+[row(12,1.8,True)]*100
    target=[row(12,.2,False),row(12,1.8,False)]
    p=kernel(donor,target,True)
    assert p[0]<.05 and p[1]>.95
    target[0]["y"]=True
    assert kernel(donor,target,True)==pytest.approx(p)
    assert kernel(donor,target,False)==pytest.approx([.5,.5])


def test_field_weights_equalize_donor_exposure_and_fallback_is_donor_prior():
    from rb_cdk2_comparators import kernel
    donor=[row(6,.2,True,"a")]*100+[row(6,.2,False,"b")]
    assert kernel(donor,[row(30,2.4,None)],True)==pytest.approx([.5])


def test_known_active_only_matches_existing_donor_classes_at_same_clock():
    from rb_cdk2_comparators import kernel
    donor=[row(12,.8,False)]*40+[dict(row(12,.8,True,field="b"),active=True)]*40
    targets=[row(12,.8,None),dict(row(12,.8,None),active=True)]
    p=kernel(donor,targets,True,timed=True)
    assert p[0]<.05 and p[1]>.95
    assert kernel(donor[:40],targets,True,timed=True)==pytest.approx([0.,0.])


def test_deployed_ridge_matches_original_and_validates_landmark():
    from rb_cdk2_comparators import fit_ridge, ridge, predict_one
    donor=[dict(row(6+6*(i%5),.4+.05*(i%30),i%3==0,"arm"+str(i%3),6*(i%4)),active=i%2==0) for i in range(120)]
    plan={"arms":{"MEKi":{"ridge":fit_ridge(donor,True,True)}}}
    target=dict(row(13,1.1,None,time=6),active=True)
    assert predict_one(plan,"MEKi",6,13,1.1,"ridge")==pytest.approx(ridge(donor,[target],True,True)[0])
    with pytest.raises(ValueError,match="landmark"):
        predict_one(plan,"MEKi",5,13,1.1,"ridge")
    with pytest.raises(ValueError,match="birth"):
        predict_one(plan,"MEKi",18,6,1.1,"ridge")
