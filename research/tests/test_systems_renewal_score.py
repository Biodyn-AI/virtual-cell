"""Small data tests independent of all historical RNA and protein files."""
import numpy as np
import pytest

from scripts import systems_renewal_score as score
from vhcell.systems_field import build_field


def test_panels():
    finite = np.ones(8,bool)
    finite[0] = False
    rna = {"Boston":finite, "EMBL":np.arange(8) != 4}
    protein = np.r_[np.arange(1.,8.),np.nan]
    plex = protein[:,None] + np.array([-1.,0.,1.])
    raw = np.r_[np.arange(2.,7.),np.nan,8.,9.]
    truth = {"Boston":dict(log2fc=protein[:,None],replicates=plex,
                           raw=raw[:,None],centered=raw[:,None]),
             "EMBL":dict(log2fc=np.r_[np.arange(6.),np.nan,np.nan][:,None])}
    menus = score.panels("Boston",truth,rna,np.arange(8)<5)
    assert np.flatnonzero(menus["primary"][1]).tolist() == [1,2,3,4,5,6]
    assert np.flatnonzero(menus["all"][1]).tolist() == [0,1,2,3,4,5,6]
    assert np.flatnonzero(menus["intersection"][1]).tolist() == [1,2,3,5]
    assert np.flatnonzero(menus["modeled"][1]).tolist() == [1,2,3,4]
    assert np.flatnonzero(menus["raw_all"][1]).tolist() == [0,1,2,3,4,6,7]
    assert np.flatnonzero(menus["raw_common"][1]).tolist() == [1,2,3,4,6]
    assert menus["diagnostic"][2] and not menus["primary"][2]
    for j in range(3):
        np.testing.assert_equal(menus[f"plex{j+1}"][0],plex[:,j])
        np.testing.assert_equal(menus[f"omit{j+1}"][0],np.delete(plex,j,1).mean(1))


def test_field_rosters():
    labels = ["renewal"] + [f"a{i}" for i in range(170)]
    names, spec = build_field(labels)
    groups = score.groups(labels,spec)
    assert len(names) == 43776 and len(groups["field"]) == 43265
    assert len(groups["own_pairs"]) == 510 and len(groups["single"]) == 170
    assert sorted(groups["pair"]+groups["single"]) == groups["field"]
    assert sorted(groups["field"]+groups["own_pairs"]) == list(range(1,43776))


def test_every_metric_and_tie():
    y = np.array([-.8,0.,.9,.2,-.4])
    chrom = np.array(["X","2","X","1","2"])
    p = np.vstack([np.zeros(5), y, y, -1.5*y])
    names, spec = build_field(["renewal","left","twin","right"])
    totals,n,metrics,alias = score.points(y,p,chrom,spec,chunk=2)
    assert alias[1] == alias[2]
    for k,(i,j,w) in enumerate(spec):
        estimate = w*p[i]+(1-w)*p[j]
        np.testing.assert_allclose(totals[:,k],[abs(y[chrom==g]-estimate[chrom==g]).sum()
                                               for g in np.unique(chrom)])
        assert n.tolist() == [1,2,2]
        assert metrics["mae"][k] == pytest.approx(abs(y-estimate).mean())
        assert metrics["mse"][k] == pytest.approx(((y-estimate)**2).mean())
        assert metrics["bias"][k] == pytest.approx((estimate-y).mean())
        if np.ptp(estimate):
            assert metrics["pearson"][k] == pytest.approx(np.corrcoef(estimate,y)[0,1])
        else:
            assert np.isnan(metrics["pearson"][k])
    assert np.array_equal(metrics["direction"][:4],[.5,1.,1.,0.])
    assert names.index("50%:left+right") > 0


def test_reselection():
    labels = ["renewal", "b", "c"]
    names,spec = build_field(labels)
    groups = score.groups(labels,spec)
    rng = np.random.default_rng(224)
    loss = rng.uniform(.01, 2., (4,len(spec)))
    sizes = np.arange(2,6)
    count = 111
    comparisons = {r["comparison"]:r for r in score.paired(loss,sizes,names,groups,count,True,chunk=3)}
    assert len(comparisons) == len(names)-1+len(groups)
    draws = np.random.default_rng(655).integers(4,size=(count,4))
    sampled = loss[draws].sum(1)/sizes[draws].sum(1)[:,None]
    for key,ids in groups.items():
        row = comparisons[key]
        gain = sampled[:,ids].min(1) - sampled[:,0]
        np.testing.assert_allclose(np.quantile(gain,[.0125,.025,.975,.9875]),
             [row[k] for k in ("lower_97_5","lower_95","upper_95","upper_97_5")])
        for j in range(4):
            keep = np.arange(4) != j
            means = loss[keep].sum(0)/sizes[keep].sum()
            assert row["omissions"][j] == pytest.approx(means[ids].min()-means[0])
    secondary = list(score.paired(loss,sizes,names,groups,count,False,chunk=4))
    assert [r["comparison"] for r in secondary] == labels[1:] + list(groups)
    assert comparisons["field"]["rivals"] == 5


def test_zero_rival_preserves_absolute_interval():
    names,spec = build_field(["renewal","a","b"])
    err = np.ones((3,len(names)))
    err[:,1] = 0.
    records = list(score.paired(err,np.ones(3),names,score.groups(names[:3],spec),20,False))
    row = next(r for r in records if r["comparison"] == "field")
    assert row["undefined"] == 20 and row["gain_pct"] is None
    assert row["lower_pct_95"] is None and row["upper_97_5"] == -1.


def test_measurement_validation_and_guard(tmp_path):
    z = np.arange(7.)
    fields = dict(genes=z,minutes=np.array([1440]),log2fc=z[:,None],valid=np.ones((7,1),bool))
    score.validate(fields,z,"EMBL")
    fields["valid"][2] = False
    with pytest.raises(ValueError):
        score.validate(fields,z,"EMBL")
    path = tmp_path / "fake"
    path.write_text("changed")
    with pytest.raises(ValueError):
        score.verified(path,"00"*32)


def test_center_before_mixing():
    y = np.array([-2., 0., 1.])
    pred = np.array([[0.,2.,9.],[8.,1.,0.]])
    target, centered = score.prepare(y,pred,np.ones(3,bool),True)
    np.testing.assert_equal(target, y)
    np.testing.assert_equal(centered, [[-2.,0.,7.],[7.,0.,-1.]])
    assert np.median((centered[0]+centered[1])/2) != 0


def test_output_panel(tmp_path):
    labels = ["renewal","base","twin"]
    names,spec = build_field(labels)
    y = np.array([-.8,0.,.9,.2,-.4])
    chrom = np.array(["X","2","X","1","2"])
    p = np.vstack([np.zeros(5), y, y])
    out = score.panel(tmp_path,"sample",y,p,chrom,names,spec,score.groups(labels,spec),False,31)
    assert out["n"] == 5 and out["distinct"] < len(names)
    assert set(out["ties"]["field"]["exact"]) >= {"base","twin"}
    assert out["records"][0]["comparison"] == "base"
    assert out["records"][-4]["comparison"] == "field"
    assert out["records"][-4]["gain"] < 0
    assert "sample.npz" in out["files"]
