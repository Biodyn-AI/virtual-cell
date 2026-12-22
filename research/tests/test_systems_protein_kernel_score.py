"""Study 716 synthetic comparisons. No outcome files and no target-dependent constants."""
from itertools import combinations
import os

import numpy as np
import pytest

from scripts import systems_protein_kernel_score as score


def test_field_partition_and_controls():
    labels = [f"old{n}" for n in range(209)] + [f"713.{x}" for x in score.TRANSIT]
    labels += [f"714.{x}" for x in score.KERNEL] + [f"715.control{i}" for i in range(22)]
    names, spec, groups = score.field(labels)
    assert len(names) == len(set(names)) == len(spec) == 101270
    assert names[:260] == labels
    assert names[260:263] == ["25%:old0+old1", "50%:old0+old1", "75%:old0+old1"]
    for tag, count, own in [("primary", 100492, 777), ("secondary", 72490, 660)]:
        group = groups[tag]
        assert len(group["field"]) == count and len(group["own_pairs"]) == own
        assert len(group["old"]) == 65417
        assert set(group["field"]) == set(group["singles"]) | set(group["pairs"])
        assert not set(group["field"]) & set(group["own_pairs"])
        idx = labels.index(score.FOCAL[tag])
        for k in group["field"]:
            assert idx not in spec[k][:2]
        for k in group["own_pairs"]:
            assert idx in spec[k][:2] and k >= len(labels)
    assert len(groups["primary"]["supervised"]) == 2035
    assert len(groups["primary"]["transfer"]) == 2147
    assert len(groups["primary"]["controls"]) == 715
    assert all(222 not in spec[k][:2] for k in groups["primary"]["supervised"])


def test_weighted_omissions_and_reselection():
    rng = np.random.default_rng(42)
    observations = rng.normal(size=15)
    p = rng.normal(size=(6,15))
    labels = list("abcdef")
    chrom = np.array(["10"]*6 + ["1"]*4 + ["X"]*3 + ["Y"]*2)
    order = np.unique(chrom)
    spec = [(k,k,1.) for k in range(6)] + [(i,j,w) for i,j in combinations(range(6),2) for w in (.25,.5,.75)]
    vectors = np.stack([w*p[i]+(1-w)*p[j] for i,j,w in spec])
    residual = abs(vectors - observations)
    panel = score.points(observations, p, chrom, spec)
    np.testing.assert_equal(panel["chromosomes"], order)
    np.testing.assert_allclose(panel["points"], residual.mean(axis=1))
    omit = np.stack([residual[:, chrom != key].mean(axis=1) for key in order])
    np.testing.assert_allclose(panel["omissions"], omit)
    assert np.max(abs(panel["points"][6:]-np.array([
        w*panel["points"][i]+(1-w)*panel["points"][j] for i,j,w in spec[6:]]))) > .02
    eligible = [k for k,(i,j,_) in enumerate(spec) if min(i,j)>0]
    own = [k for k,(i,j,_) in enumerate(spec) if i==0 and j!=0]
    groups = {"test": {"field":eligible, "own_pairs":own}}
    draws = 1021
    calc = score.uncertainty(panel, {"test":0}, groups, draws, chunk=11)["test"]
    choice = np.random.default_rng(655).integers(len(order),size=(draws,len(order)))
    boot = np.vstack([residual[:, np.concatenate(
        [np.flatnonzero(chrom == order[c]) for c in sample])].mean(axis=1) for sample in choice])
    assert len(set(boot[:,eligible].argmin(axis=1)))>1
    for j,k in enumerate(calc["indices"]):
        expected = score.naive(boot[:,0],boot[:,k:k+1])[0][0]
        np.testing.assert_allclose(calc["intervals"][j], expected, atol=1e-12)
    for k, row in enumerate(calc["selected"]):
        idx = groups["test"][row["group"]]
        winner = np.array(idx)[np.argmin(panel["points"][idx])]
        assert row["winner"] == winner and row["draws"] == draws
        expected, _ = score.naive(boot[:,0],boot[:,idx].min(axis=1,keepdims=True))
        np.testing.assert_allclose([row[key] for key in score.BOUNDS], expected[0], atol=1e-12)
        np.testing.assert_allclose(row["omissions"], omit[:,idx].min(axis=1)-omit[:,0], atol=1e-13)
        np.testing.assert_equal(row["omission_indices"], np.array(idx)[omit[:,idx].argmin(axis=1)])


def test_undefined_percentages_and_ties():
    x = np.array([[0.,2.],[1.,2.],[2.,2.]])
    y = np.array([3., 1., 1.])
    intervals, bad = score.naive(y,x)
    assert np.isnan(intervals[0,4:]).all() and np.isfinite(intervals[0,:4]).all()
    np.testing.assert_equal(bad, [1,0])
    panel = dict(sums=np.array([[2.,1.,1.],[2.,1.,1.]]),counts=np.ones(2),
                 points=np.array([2.,1.,1.]),omissions=np.array([[2.,1.,1.],[2.,1.,1.]]))
    trial = score.uncertainty(panel, {"test":0}, {"test":{"field":[1,2]}}, 32, chunk=1)["test"]
    assert trial["selected"][0]["winner"] == 1
    assert trial["selected"][0]["gain"] == -1.


def test_repeat_and_gate():
    assert score.schedule("primary", [0.,.01]) == [16384,65536]
    assert score.schedule("primary", [0.,0.]) == [16384]
    assert score.schedule("omit2", [.01,.01]) == [16384]
    good = [dict(gain=.01, lower_97_5=.001, omissions=[.2,.005], draws=d) for d in (16384,65536)]
    assert score.passed(good) and not score.passed(good[:1])
    assert not score.passed([good[0],dict(good[1], omissions=[0.,.1])])
    assert not score.passed([good[0],dict(good[1], lower_97_5=-.01)])


def test_guard_excludes_labels_before_approval(tmp_path):
    permitted = {tmp_path/"a"/"inputs"/"safe.npz"}
    hook = score.guard(tmp_path, permitted, tmp_path/"output")
    hook("open", (str(next(iter(permitted))), "r"))
    for name in ["score_only/EMBL.npz", "folds/Boston/Turku.npz", "other/response.xlsx"]:
        with pytest.raises(PermissionError):
            hook("open", (str(tmp_path/name), "r"))
    with pytest.raises(PermissionError):
        hook("socket.connect", ())


@pytest.mark.skipif("FAST716" not in os.environ, reason="optional exact compiled quantile routine")
@pytest.mark.parametrize("draws", [5, 400, 16384, 65536])
def test_acceleration_worst_cases(draws):
    rng = np.random.default_rng(52)
    y = rng.uniform(.01, 2, size=draws)
    x = rng.uniform(.01, 2, size=(draws, 14))
    x[:,1] = 0.
    x[:,2] = y
    x[:,3] = 1.
    x[:,4] = np.arange(draws)
    x[:,5] = x[::-1,4]
    x[:,6] = 1 + np.arange(draws)%4
    x[:,7] = np.nextafter(y, np.inf)
    x[:min(512,draws),8] = 100.
    x[:min(512,draws),9] = .00001
    x[:,10] = np.nextafter(y, 0)
    x[:1,11] = 0.
    x[:,12] = np.where(np.arange(draws)%20,1.,2.)
    x[:,13] = abs(np.cos(np.arange(draws)))
    actual, zeros = score.accelerator(os.environ["FAST716"])(y, x)
    expected, expected_zeros = score.naive(y,x)
    np.testing.assert_equal(zeros,expected_zeros)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-14)


def test_forecast_validation_rejects_bad_axis_and_padding():
    masks = np.array([True,False,True])
    source = dict(genes=np.array(list("ABC")),chromosome=np.array(list("1XY")),valid=masks,
                  minutes=np.array([1440]))
    labels = ["one","two"]
    packet = dict(**source,names=np.array(labels),predictions=np.ones((2,3)))
    with pytest.raises(ValueError):
        score.check_forecast(source,packet,labels)
    packet["predictions"][:,1] = 0.
    np.testing.assert_equal(score.check_forecast(source,packet,labels),packet["predictions"])
    for bad in (dict(genes=source["genes"][::-1]),dict(minutes=[100]),dict(names=["two","one"]),
                dict(chromosome=source["chromosome"][::-1]),dict(valid=~masks)):
        with pytest.raises(ValueError):
            score.check_forecast(source,packet|bad,labels)
    packet["protein"] = packet.pop("predictions")
    packet["minutes"] = [0,180,360,720,1080,1440]
    del packet["chromosome"]
    np.testing.assert_equal(score.check_forecast(source,packet,labels,transit=True),packet["protein"])


def test_same_panel_and_omissions():
    from hashlib import sha256
    mask = np.array([True, False, True, True])
    source = dict(genes=np.array(list("ABCD")),chromosome=np.array(list("12XY")),
                  minutes=np.array([1440]))
    bundle = dict(**source,valid=mask)
    reps = np.arange(12.).reshape(4,3)
    reps[1] = np.nan
    answers = dict(**source,mask=mask,y=reps.mean(axis=1),replicates=reps,
                   omissions=(reps.sum(axis=1)[:,None]-reps)/2)
    for k in range(3):
        values = score.panel_values(bundle,answers,f"omit{k+1}",sha256(mask).hexdigest())
        np.testing.assert_equal(values, np.delete(reps[mask],k,axis=1).mean(axis=1))
    with pytest.raises(ValueError):
        score.panel_values(bundle,answers,"primary",sha256(~mask).hexdigest())
    answers["omissions"][2,2] += 1.
    with pytest.raises(ValueError):
        score.panel_values(bundle,answers,"omit3",sha256(mask).hexdigest())


def test_individual_attribution_and_reversal():
    table = dict(indices=np.array([0,2]),intervals=np.array([[.02,.04,.05,.06,0,1,2,3],
                                                            [-.05,-.03,.04,.08,0,1,2,3]]),
                 undefined=np.zeros(2,dtype=int))
    panel = dict(points=np.array([.3,.2,.1,.4]),
                 omissions=np.array([[.3,.2,.1,.4],[.4,.2,.3,.5]]))
    rows = score.individuals(panel,table,1,16384,3)
    assert rows[0]["winner"] == 0 and rows[0]["lower_97_5"] == .02
    assert rows[1]["winner"] == 2 and rows[1]["lower_pct_95"] == 1.
    assert rows[1]["omission_indices"] == [2,2]
    np.testing.assert_allclose(rows[1]["omissions"], [-.1,.1])


def test_worker_reads(tmp_path):
    root = tmp_path/"prior"
    site = "EMBL"
    files = sorted(str(x.relative_to(tmp_path)) for x in score.views.permitted_paths(root,site))
    item = dict(training=["Boston","Turku"],opened=files)
    score.check_worker(root,site,item,"opened")
    for changed in [dict(training=["Boston","EMBL"]),dict(opened=files[:-1]),
                    dict(opened=files+["prior/folds/EMBL/EMBL.npz"]),
                    dict(opened=files+["other/score_only/EMBL.npz"])]:
        with pytest.raises(ValueError):
            score.check_worker(root,site,item|changed,"opened")

