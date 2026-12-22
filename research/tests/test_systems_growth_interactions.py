"""946. Ordered response, inverse, plate separation and line balance."""
import numpy as np
import pandas as pd
from scripts import systems_growth_interactions as model


def test_closed_form_and_inversion():
    m = np.array([45.,-30.,102.,-140.,50.])
    a = np.array([[10.,70.]]*5)
    b = np.array([[.15,1.9]]*5)
    t = np.array([-3.,2.,.1,-.4,1.])
    for linear in (False,True):
        response = model.response(m,a,b)
        y = model.evaluate(response,t,linear)
        np.testing.assert_allclose(model.inverse(response,y,linear),t,rtol=0.,atol=1.e-9)
        np.testing.assert_allclose(model.evaluate(response,0.,linear),m.clip(-96,96),atol=1.e-10)
        np.testing.assert_allclose(model.evaluate(model.response(m,a[:,::-1],b[:,::-1]),t,linear),y)
    x = model.response(m,a,np.ones_like(b))
    np.testing.assert_allclose(model.evaluate(x,t,False),-100*np.tanh((model.z(m)+t)*.5))
    np.testing.assert_allclose(model.inverse(x,np.full(5,400.),False),-4.,atol=1.e-9)


def test_two_roles_and_exclusion_of_query_slopes():
    rows = pd.DataFrame(dict(line=['a','b','a','a'],first=['x','x','y','x'],second=['y','y','x','y'],
                             dose_a=[1.,1.,2.,1.],dose_b=[2.,2.,1.,2.]))
    slopes = np.array([[.2,.4],[1.,1.],[.6,.5],[1.2,1.8]])
    actual = model.shrink(rows,slopes,2)
    np.testing.assert_allclose(actual,[[.2,.4],[1.,1.],[.5,.35],[.7,1.1]])


def test_line_medians_and_sparse_fallback():
    group = np.array([0,0,0,0,0,1,0,1,2])
    line = np.array([0,0,0,1,2,1,3,3,4])
    t = np.array([-4.,1.,1.,0.,3.,1.])
    features,count = model.donors(group,line,t)
    np.testing.assert_allclose(features,[[.2,.5,1.,2.,2.6],[0]*5,[0]*5])
    np.testing.assert_array_equal(count,[3,1,0])


def test_receipt_identity(tmp_path):
    import json
    model.write_receipt({'FF.npz':'alpha'},tmp_path)
    receipt = json.loads((tmp_path/'issued.json').read_text())
    assert receipt['study']==946 and receipt['files']=={'FF.npz':'alpha'}
    assert receipt['parent']==model.PARENT and receipt['plan']==model.PLAN
