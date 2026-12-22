"""Synthetic numerical tests. The known 726 trajectories never enter fixtures."""
import numpy as np
import pytest
from scripts import systems_rapid_glycolysis as r
from vhcell import glycolysis_minute_reference_v1 as core
from vhcell import systems_metabolite_context as bath


def graph_fixture():
    genes = np.array("PKM HK1 GPI EGFR MAPK8 CSNK2A1 ULK1 ULK2".split())
    graph = dict(genes=genes, nodes=genes, accession=np.array(["P19367","P19367","P06744","P14618","P14618"]),
                 substrate_gene=np.array([1,1,2,0,0]),residue=np.array(list("SSSYT")),position=np.array([124,364,185,148,365]),
                 site_conflict=np.zeros(5,bool),site_activity=np.array([1,1,-1,-1,1]),site=np.array([0,0,1,1,2,3,4]),
                 operation=np.ones(7,int),enzyme_gene=np.array([6,7,6,7,5,3,4]),enzyme_node=np.array([6,7,6,7,5,3,4]))
    classes = {name:graph[name].copy() for name in ("site","operation","enzyme_gene")}
    classes["kinase_compatible"] = np.ones(7,bool)
    return graph,classes


def test_exact_graph():
    g,k = graph_fixture()
    assert r.indices(g,k) == [0,1,2,3,4]
    # Changing row order cannot alter the chosen residue identity.
    g["position"][:2] = [364,124]
    assert r.indices(g,k) == [1,0,2,3,4]


@pytest.mark.parametrize("name,index,wrong",[
    ("position",4,364),("residue",3,"T"),("site_activity",4,-1),("accession",3,"P00000"),
    ("substrate_gene",0,2),("site_conflict",1,True),("operation",4,-1),("enzyme_node",3,-1),
    ("enzyme_gene",5,4),("kinase_compatible",1,False)])
def test_bad_identity_or_sign_fails(name,index,wrong):
    g,k = graph_fixture()
    (g if name in g else k)[name][index] = wrong
    with pytest.raises(ValueError):
        r.indices(g,k)


def sites():
    signal = np.zeros((9,5))
    signal[1:] = np.log2([.8,.8,1.1,1.4,1.6])
    return signal


def test_shared_not_compounded_and_separate_pkm2():
    p = r.occupancy(sites())
    assert len(set(r.CASES)) == 12
    for name in r.CASES:
        assert not ("t365" in name and "y148" in name)
        expected = [.8 if "hk" in name else 1., .9 if "gpi" in name else 1.,
                    .6 if "y148" in name else 1.6 if "t365" in name else 1.]
        factors = r.factors(p,name)
        np.testing.assert_array_equal(factors[0],1.)
        np.testing.assert_allclose(factors[1:],np.tile(expected,(8,1)))
    with pytest.raises(ValueError):
        r.factors(p,"hk_gpi_y148_t365")


@pytest.mark.parametrize("row,col,value",[(1,0,0.),(1,2,np.nan),(1,3,1.),(0,4,.1),(1,4,-1e5)])
def test_invalid_occupancy_or_divergence(row,col,value):
    raw = sites()
    raw[row,col] = value
    with pytest.raises(ValueError):
        r.occupancy(raw)


def test_two_state_algebra():
    p = np.linspace(.001,.999,45)
    source = np.tile(p[:,None],(1,5))
    for sign,case,j in ((1,"hk",0),(-1,"gpi",1),(-1,"y148",2),(1,"t365",2)):
        endpoint = r.factors(source,case)[:,j]
        for ratio in np.logspace(0,12*sign,9):
            conditional = ((1.-p) + ratio*p) / (.5+.5*ratio)
            assert np.all(conditional >= np.minimum(endpoint,1.)-1.e-14)
            assert np.all(conditional <= np.maximum(endpoint,1.)+1.e-14)
        np.testing.assert_allclose(conditional,endpoint,atol=2e-12)


def test_exact_rate_scaling_and_unchanged_affinity():
    x = core.nominal_initial_state()
    x["ATP"] /= 2.
    signal = np.array([-.15,.32,-.17,.08])
    scale = np.array([.78,1.03,.86])
    nominal = core.rates(x,core.nominal_parameters())
    modified = r.parameters(signal,scale)
    actual = core.rates(x,modified)
    for name,v in zip(("HK1","GPI","PFKP","GAPDH"),2.**signal):
        nominal[name] *= v
    for name,v in zip(("HK1","GPI","PKM2"),scale):
        nominal[name] *= v
    for name,value in nominal.items():
        assert actual[name] == pytest.approx(value, rel=2e-13, abs=1e-14)
    for key in ("PKM2_Conc","PKM2_K_a_PEP","PKM2_K_i_PEP","GPI_Km_G6P"):
        assert modified[key] == core.nominal_parameters()[key]


def test_numerical_audit_rejects_altered_rates_and_meters():
    stock = np.tile(bath.start(.01,.003),(91,1))
    drive,factors = np.zeros((9,4)),np.ones((9,3))
    rates = np.tile(list(core.rates(dict(zip(bath.STATES,stock[0,:27].tolist())),core.nominal_parameters()).values()),(91,1))
    assert max(r.audit(stock,rates,drive,factors,True).values()) == 0.
    rates[28,10] *= .8
    with pytest.raises(ArithmeticError):
        r.audit(stock,rates,drive,factors,True)
    rates[28,10] = rates[0,10]
    stock[23,bath.L] += 1.e-8
    with pytest.raises(ArithmeticError):
        r.audit(stock,rates,drive,factors,True)


def test_comparison_definition():
    parent = np.tile(bath.start(.01,.003),(91,1))
    modified = parent.copy()
    modified[12,3] /= 2.
    record = r.comparison((modified,modified),(parent,parent))
    assert record["F6P"]["t_peak"] == 12 and record["F6P"]["peak"] == -1.
    assert record["F6P"]["terminal"] == 0.


def test_segment_integration_and_boundary(monkeypatch):
    from types import SimpleNamespace
    calls=[]
    def segment(fun, span, start, *, t_eval, **kw):
        assert np.isfinite(kw["jac"](span[0],start)).all()
        assert kw["method"] == "BDF" and kw["rtol"] == 1.e-12
        assert kw["first_step"] == 1.e-8
        lo,hi = span
        np.testing.assert_equal(t_eval,np.arange(lo+1,hi+1))
        slope = fun(hi,start)
        assert slope[bath.G] == -slope[-3]
        assert slope[bath.L] == slope[-2]
        calls.append(span)
        return SimpleNamespace(success=True, t=t_eval, y=np.tile(start[:,None],(1,len(t_eval))))
    monkeypatch.setattr(r,"solve_ivp",segment)
    x = bath.start(.013,.001)[:27]
    signal = np.zeros((9,4))
    activity = r.factors(r.occupancy(sites()),"hk_gpi_y148")
    y,v = r.solve(x,signal,activity,True,"fine")
    assert len(calls) == 8
    assert y.shape == (91,30)
    assert v.shape == (91,17)
    assert v[5,10]/v[0,10] == pytest.approx(.6)
    assert v[2,10]/v[0,10] == pytest.approx(.84)
    assert r.audit(y,v,signal,activity,True)["rate"] < 1.e-13


def test_grade_gate_and_separate_pkm2_scenarios():
    assert r.CASES[:4] == ("amount","hk","gpi","hk_gpi")
    assert all((name.rpartition("_")[0] or "amount") in r.CASES[:4] for name in r.CASES[4:])
    x,v=np.ones((91,30)),np.ones((91,17))
    assert r.check_grade((x,v),(x,v))==dict(states=0.,rates=0.)
    with pytest.raises(ArithmeticError):
        r.check_grade((x,v),(x,v*1.001))
