"""Study 725 synthetic tests. Direct enumeration checks the registered calculations."""
from itertools import combinations

import numpy as np
import pytest

from scripts import systems_response_clock_score as score


def labels():
    return [f"old{j}" for j in range(209)] + ["713."+k for k in score.old.TRANSIT] + [
        f"transfer{j}" for j in range(39)] + ["724."+k for k in score.LABELS]


def test_two_rosters_and_all_aliases():
    doc = score.field(labels())
    assert len(set(doc["names"]))==118301
    assert doc["nominee"]==260
    ids = doc["groups"]
    assert {name:len(ids[name]) for name in ("field","matched","singles","matched_singles",
            "own_pairs","matched_own","legacy","old","unsupervised","added","clock")} == dict(
        field=117460, matched=87001, singles=280, matched_singles=241, own_pairs=840, matched_own=723,
        legacy=101270,old=65417,unsupervised=73151,added=2262,clock=590)
    assert set(ids["matched"]).issubset(ids["field"])
    assert set(ids["matched_singles"]) | set(ids["matched_pairs"]) == set(ids["matched"])
    assert len(set(ids["field"]) | set(ids["own_pairs"])) == 118300
    for i in ids["matched"]:
        assert all(j<221 or j>260 for j in doc["spec"][i][:2])
    for alias in ("724.original_24","713.transit","724.day_24","713.constant_protein",
                  "724.original_12","713.recent"):
        assert labels().index(alias) in ids["matched"]
    assert len(doc["effects"]) == len(set(map(tuple,doc["effects"]))) == 41
    named = {(labels()[i],labels()[j]) for i,j in doc["effects"]}
    for pair in [("shifted_12","day_12"),("original_24","median_24"),
                 ("shifted_24","shifted_shuffle_24"),("original_12","original_shuffle_12"),
                 ("median_12","median_24"),("marginal_12","marginal_24"),("marginal","reassigned")]:
        assert tuple("724."+k for k in pair) in named


def test_reproduction_and_invalid_clock_padding():
    base = dict(names=np.array(labels()[:260]),predictions=np.zeros((260,5)),
                genes=np.array(list("ABCDE")),valid=np.array([True,False,True,True,False]))
    for k,j in enumerate((209,219,216)):
        base["predictions"][j,2] = k+1.
    z = np.zeros((21,5))
    for k,name in enumerate(("original_24","original_12","day_24")):
        z[score.LABELS.index(name),2] = k+1.
    update = dict(names=np.array(score.LABELS),genes=base["genes"],valid=base["valid"],
                  protein=z,minutes=np.array(1440))
    assert max(score.check(base,update).values()) == 0.
    for bad in [dict(genes=base["genes"][::-1]),dict(minutes=[1440]),dict(valid=~base["valid"]),
                dict(names=update["names"][::-1]),dict(protein=z+.5)]:
        with pytest.raises(ValueError):
            score.check(base,update|bad)
    z[score.LABELS.index("day_24"),2] += 1.e-7
    with pytest.raises(ValueError):
        score.check(base,update)


def test_paired_contrasts_and_restriction_against_gene_resampling():
    rng = np.random.default_rng(15)
    p = rng.normal(size=(5,17))
    y = rng.normal(size=17)
    chrom = np.array(list("11112222333333XXX"))
    covered = chrom!="2"
    covered[:2] = False
    pairs = list(combinations(range(5),2))
    draws = 173
    for mask in [np.ones(len(y),bool),covered]:
        panel = score.fixed_panel(y,p,chrom,mask)
        rows = score.contrasts(panel,pairs,draws)
        assert len(rows)==len(pairs)
        g = np.unique(chrom[mask])
        samples = np.random.default_rng(655).integers(len(g),size=(draws,len(g)))
        abs_loss = abs(p-y)
        losses = np.vstack([abs_loss[:,np.concatenate([np.flatnonzero((chrom==g[i])&mask)
                                                      for i in draw])].mean(1) for draw in samples])
        for (i,j),row in zip(pairs,rows,strict=True):
            assert row["candidate"]==i and row["winner"]==j
            assert row["draws"]==draws
            diff = losses[:,j]-losses[:,i]
            limits = np.hstack([np.quantile(v,[.0125,.025,.975,.9875])
                                for v in (diff,100*diff/losses[:,j])])
            np.testing.assert_allclose([row[k] for k in score.old.BOUNDS],limits,atol=1.e-12)
            np.testing.assert_allclose(row["omissions"],[(abs_loss[j]-abs_loss[i])[mask&(chrom!=k)].mean()
                                                         for k in g])
            assert row["gain"] == pytest.approx((abs_loss[j]-abs_loss[i])[mask].mean())


def test_independent_positive_triggers_and_decisions():
    good = dict(draws=16384,gain=.2,lower_97_5=.1,omissions=[.3,.4])
    assert score.old.schedule("primary",[-.2,.1]) == [16384,65536]
    assert score.old.schedule("omit1",[-.2,.1]) == [16384]
    assert score.positive([good])
    assert not score.positive([good,good|dict(lower_97_5=0)])
    assert not score.positive([good|dict(omissions=[.3,-.4])])
    assert not score.old.passed([good])
    assert score.old.passed([good,good|dict(draws=65536)])


def test_clock_reassignment_and_fallback():
    mask=np.array([True,True,False,True])
    original=np.array([200.,320.,1440.,640.])
    shifted=np.array([900.,1440.,1440.,2880.])
    order=np.array([1,3,2,0])
    clock=dict(covered=mask,original=original,shifted=shifted,order=order,
               original_shuffle=original[order],shifted_shuffle=shifted[order],
               median=np.array([320.,320.,1440.,320.]),day=np.full(4,1440.))
    assert score.clock_checks(clock)==320.
    for bad in [dict(order=order[::-1]),dict(original_shuffle=original),
                dict(shifted=original),dict(covered=~mask),dict(day=original)]:
        with pytest.raises(ValueError):
            score.clock_checks(clock|bad)


def test_confirm_first_twenty_effects_reproduce_fixed_intervals():
    rng = np.random.default_rng(16)
    p = rng.normal(size=(6,17))
    y = rng.normal(size=17)
    chrom = np.array(list("11112222333333XXX"))
    panel = score.fixed_panel(y,p,chrom,np.ones(len(y),bool))
    table = score.old.uncertainty(panel,{"a":1},{"a":{"field":[0,2,3,4,5]}},253)["a"]
    rows = score.contrasts(panel,[(1,0),(1,4),(1,5),(0,5)],253)
    score.check_effects(table,rows,1)
    rows[1]["lower_pct_95"] -= .1
    with pytest.raises(ValueError):
        score.check_effects(table,rows,1)
