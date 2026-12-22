from io import StringIO
import numpy as np
import pytest

from scripts import systems_polysomes_reference as ref


def test_quantiles_ties_and_detection_majority_any_group():
    x=np.array([[4,4,8],[2,4,2]],float)
    z=ref.quantiles(np.log2(x))
    np.testing.assert_equal(z,[[1.5,1.5,2.5],[1.5,2.5,1.5]])
    x=np.ones((18,4))
    x[0,3]=0
    above=np.zeros_like(x,bool)
    above[[0,3,6,9,12,15],0]=True
    above[-2:,1]=True
    above[1:3,2]=True
    above[:,3]=True
    np.testing.assert_equal(ref.eligible(x,above),[False,True,True,False])


def test_average_spots_then_probes_and_leave_unsupported_missing():
    x=np.array([[0,2,7,10],[3,5,8,2]],float)
    levels,n=ref.aggregate(x,["a","a","b","z"],dict(a=0,b=0),2)
    np.testing.assert_equal(n,[2,0])
    np.testing.assert_allclose(levels,[[4,np.nan],[6,np.nan]],equal_nan=True)


def test_platform_crosswalk_disagreement_and_ambiguous_names():
    catalog=[dict(status="Approved",symbol="A",entrez_id="17",alias_symbol="",prev_symbol="AA|Z"),
             dict(status="Approved",symbol="B",entrez_id="18",alias_symbol="Z",prev_symbol="")]
    official="!platform_table_begin\nID\tGENE_SYMBOL\tGENE\np1\tA\t17\np2\tAA\t\np3\tB\t17\n"
    official+="p4\t\t18\np5\tZ\t\np6\tA /// B\t17\np7\tA\t\np7\tB\t\n!platform_table_end\n"
    assert ref.annotation(StringIO(official),catalog,["B","A"])=={"p1":1,"p2":1,"p4":0}


def test_read_controls_and_raw_column_order():
    header = "FEATURES\tFeatureNum\tControlType\tProbeName\tgIsWellAboveBG\tgProcessedSignal\n"
    rows = "DATA\t5\t0\tA\t1\t3.9\nDATA\t1\t-1\tB\t0\tmissing\nDATA\t2\t0\tC\t0\t4\n"
    found = ref.features(StringIO(header+rows))
    assert found == {(5,"A"):(3.9,True),(2,"C"):(4.,False)}
    with pytest.raises(ValueError):
        ref.features(StringIO(header+rows+rows))
    with pytest.raises(ValueError):
        ref.features(StringIO((header+rows).replace("gProcessedSignal","untrusted")))


def test_arm_endpoint_preserves_changes_without_physical_pairing():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(3,2,3,5))
    x[:,:,:,3]=np.nan
    y=ref.endpoints(x)
    np.testing.assert_allclose(y["change"],x[:,1].mean(1)-x[:,0].mean(1),equal_nan=True)
    np.testing.assert_allclose(y["y"],y["change"][1]-y["change"][0],equal_nan=True)
    np.testing.assert_allclose(y["y_sub"],y["change"][1]-y["change"][2],equal_nan=True)
    np.testing.assert_equal(y["complete"],[True,True,True,False,True])
    np.testing.assert_allclose(ref.endpoints(x[:,:,::-1])["y"],y["y"],equal_nan=True)
