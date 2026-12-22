"""Synthetic-only tests for authorized postlock extraction."""
import json

import numpy as np
import pytest

from scripts import systems_site_reference_extract as extract
from scripts.systems_phosphosites import digest


def test_forecast_lock_checks_every_file_and_names(tmp_path):
    p=tmp_path/"issued.json"
    lines={}
    for name in ("Feng.npz","Gross.npz"):
        (tmp_path/name).write_bytes(name.encode())
        lines[name]=digest(tmp_path/name)
    p.write_text(json.dumps(dict(study=659,files=lines)))
    pin=digest(p)
    extract.verify_lock(tmp_path,pin)
    with pytest.raises(ValueError):
        extract.verify_lock(tmp_path,"0"*64)
    (tmp_path/"Feng.npz").write_bytes(b"damage")
    with pytest.raises(ValueError):
        extract.verify_lock(tmp_path,pin)
    p.write_text(json.dumps(dict(study=659,files={})))
    with pytest.raises(ValueError):
        extract.verify_lock(tmp_path,digest(p))


def test_measurement_projection_aligns_treatment_and_control_then_subtracts():
    labels="HIJKLMNOPQ"
    body=b'<c r="G7"><v>\xff</v></c>'
    for col,value in zip(labels,(1,4,10,20,3,5,4,3,None,9)):
        if value is not None:
            body+=f'<c r="{col}7"><v>{value}</v></c>'.encode()
    got=extract.pairs(body,7,labels)
    np.testing.assert_equal(got,[[9,2,3,np.nan],[16,1,-1,5]])
    with pytest.raises(ValueError):
        extract.pairs(body,8,labels)


def test_backbones_equally_weighted_and_all_replicates_required():
    a=np.full((2,4),2.)
    b=np.full((2,4),4.)
    c=np.full((2,4),9.)
    c[0,2]=np.nan
    summary=extract.aggregate({"A":[a,b],"B":[c]})
    assert summary[1,2]==6 and summary[0,2]==3
    q=summary[:,None,:].copy()
    q[0,0,3]=np.nan
    total=np.ones_like(q)
    out=extract.panel({"channel":np.array(["g"]),"minutes":np.arange(4)},q,total)
    np.testing.assert_equal(out["log2fc"],[[6.,6.,4.5,np.nan]])
    np.testing.assert_equal(out["corrected"],[[5.,5.,3.5,np.nan]])
    assert not out["complete"].any() and out["finite"].sum()==3


def test_prefer_site_free_total_over_more_numerous_backbones():
    stock={1:np.full((2,4),1.),2:np.full((2,4),2.),3:np.full((2,4),3.)}
    roster=[[1,"P","one",False],[2,"P","two",False],[3,"P","three",True]]
    total,policy=extract.total_rows(stock,roster)
    np.testing.assert_equal(total["P"],3.)
    assert policy["P"]=="site_free"
    total,policy=extract.total_rows(stock,roster[:-1])
    np.testing.assert_equal(total["P"],1.5)
    assert policy["P"]=="all"


def test_repeated_channels_keep_one_median_and_never_orient():
    design=dict(channel=["Y1","Y2"],total=["T1",""],minutes=[1,2])
    measurements=dict(Y1=[-1.,2.],Y2=[3.,1.],T1=[1.,-.5])
    out=extract.gross(design,measurements)
    np.testing.assert_equal(out["log2fc"],[[-1.,2.],[3.,1.]])
    np.testing.assert_equal(out["corrected"],[[-2.,2.5],[np.nan,np.nan]])
    assert out["by_run"].shape==(1,2,2)


def test_cached_number_after_formula_is_not_silently_lost():
    body=(b'<c r="H7"><v>4</v></c><c r="I7"><v>2</v></c>'
          b'<c r="J7"><f>arbitrary_formula</f><v>5.5</v></c><c r="K7"><v>1</v></c>'
          b'<c r="L7" t="e"><v>#N/A</v></c><c r="M7" s="1"/>'
          b'<c r="N7" t="n"><f t="shared" si="22"/><v>-2.5</v></c>')
    a=extract.pairs(body,7,"HIJKLMNOPQ")
    np.testing.assert_equal(a,[[1.5,np.nan,-6.5,np.nan],[-1.,np.nan,np.nan,np.nan]])
    with pytest.raises(ValueError):
        extract.pairs(b'<c r="H7"><f>unknown</f></c>',7,"HIJKLMNOPQ")


def test_registered_text_na_does_not_treat_numeric_102_as_missing():
    body=b'<c r="H7"><v>102</v></c><c r="J7" t="s"><v>102</v></c><c r="L7"><v>0</v></c>'
    x=extract.pairs(body,7,"HIJKLMNOPQ",na_index=102)
    assert np.isnan(x[0,0]) and x[0,1]==-102
    with pytest.raises(ValueError):
        extract.pairs(body,7,"HIJKLMNOPQ",na_index=103)
