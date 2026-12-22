"""Study 737. Synthetic endpoints only."""
import numpy as np
import pytest
from scripts import systems_external_timing_score as score


def roster():
    return (["raw_1000", "reliability", *[f"prior{i}" for i in range(207)]]
            + ["713." + k for k in score.old.TRANSIT]
            + ["714." + k for k in score.old.KERNEL] + [f"715.control{i}" for i in range(22)]
            + ["724." + k for k in score.clock.LABELS] + ["736." + k for k in score.fresh.NAMES])


def test_roster_and_supervision_are_independent():
    labels = roster()
    doc = score.field(labels)
    masks = doc["groups"]
    assert len(doc["names"]) == 135751 and len(masks["field"]) == 134850
    assert len(masks["legacy"]) == 118301 and len(masks["matched"]) == 102051
    assert len(masks["matched_singles"]) == 261 and len(masks["matched_own"]) == 783
    assert len(masks["added"]) == 532 and len(masks["learners"]) == 22 and len(masks["simple"]) == 35
    assert len(doc["effects"]) == 22 and len(set(map(tuple, doc["effects"]))) == 22
    expected = [n for n, (i, j, _) in enumerate(doc["spec"]) if 281 not in (i, j)
                and not (labels[i].startswith(("714.", "715.")) or labels[j].startswith(("714.", "715.")))]
    assert expected == masks["matched"]
    assert set(masks["field"] + masks["own_pairs"] + [281]) == set(range(135751))
    with pytest.raises(ValueError):
        score.field(labels[:281]+labels[:280:-1])


def test_alias_detection_and_invalid_packets():
    genes = np.array(["A", "B", "C", "D"])
    mask = np.array([True, True, False, True])
    raw = np.array([[.2, 1., 0., -3.]])
    forecasts = np.ones((20,4))*np.arange(20)[:,None]
    forecasts[:,2] = 0.
    forecasts[19] = raw[0]
    forecasts[[1,4]] = forecasts[0]
    prior = dict(genes=genes, valid=mask, minutes=np.array([1440]), names=np.array(["raw_1000"]),
                 predictions=raw)
    new = dict(genes=genes, valid=mask, minutes=np.array([1440]), names=np.array(score.fresh.NAMES),
               protein=forecasts)
    duplicate = score.check(prior, new, "Turku")
    assert len(duplicate) == 4 and ["raw_1000", "736.external_raw"] in duplicate
    for changes in ({"minutes":np.array([60])},{"valid":~mask},{"genes":genes[::-1]},
                    {"names":new["names"][::-1]},{"protein":forecasts+1},{"score":4}):
        with pytest.raises(ValueError):
            score.check(prior, new | changes, "Turku")
    forecasts[1,0] = 4.
    with pytest.raises(ValueError):
        score.check(prior, new, "Turku")


def test_chromosome_draws_reselect_and_keep_all_aliases():
    y = np.array([0., .3, -.4, .1])
    p = np.array([y+.2, y+.2, y+[0.,0.,.5,.4], y+[.5,.5,0.,0.]])
    chrom = np.array(["1", "1", "2", "3"])
    names, spec = score.old.build_field(["m", "duplicate", "s", "t"])
    groups = dict(field=[k for k,(i,j,_) in enumerate(spec) if min(i,j)>0],
                  own_pairs=[k for k,(i,j,_) in enumerate(spec) if i==0 and j!=0],
                  singles=[1,2,3], opposite=[2,3])
    totals = score.old.points(y, p, chrom, spec)
    fixed = score.old.uncertainty(totals,{"m":0},{"m":groups},512,chunk=2)["m"]
    assert list(fixed["indices"]) == list(range(1,len(names)))
    assert not fixed["intervals"][0].any()
    draws = np.random.default_rng(655).choice(np.unique(chrom), size=(512,3))
    errors = abs(p-y)
    def direct(t):
        idx = np.concatenate([np.flatnonzero(chrom==g) for g in t])
        vector = errors[:,idx].mean(axis=1)
        return min(vector[2:])-vector[0]
    gains = [direct(row) for row in draws]
    row = next(r for r in fixed["selected"] if r["group"]=="opposite")
    np.testing.assert_allclose([row[k] for k in score.old.BOUNDS[:4]],
                               np.quantile(gains,[.0125,.025,.975,.9875]), atol=1e-14)
    assert score.old.schedule("primary",[-1., .01]) == [16384,65536]
    assert score.old.schedule("omit1",[.01]) == [16384]
