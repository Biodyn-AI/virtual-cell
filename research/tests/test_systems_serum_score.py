"""Direct synthetic checks of study 756, without assay inputs."""
from copy import deepcopy
import gzip
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import systems_serum_score as scorer


def inputs(rotations=2):
    names = ["688.zero", "integrated", "posterior", "simple"]
    groups = {"legacy": ["integrated", "688.zero"], "partial": ["posterior", "simple"]}
    c = np.array(["10", "10", "2", "X", "X", "X"])
    y = np.ones((6, rotations))
    p = np.zeros((4, *y.shape))
    # Dyadic fractions make tied sums exact under either accumulation order.
    p[1, :3] = .75
    p[2] = .9375
    p[3, 3:] = .5
    p[1, :, 1] += .125
    p[3, :, 0] += .25
    # Mean residual is zero. Mean absolute error is positive.
    p[2, :, ::2] += .125
    return p, y, c, names, groups, y * .5


def direct(p, y, names):
    estimates = list(p)
    labels = names.copy()
    pairs = [(m, m) for m in names]
    for i, j in combinations(range(len(p)), 2):
        for weight in (1, 2, 3):
            estimates.append((weight*p[i] + (4-weight)*p[j])/4)
            labels.append(f"{weight*25}%:{names[i]}+{names[j]}")
            pairs.append((names[i], names[j]))
    return np.abs(np.stack(estimates)-y), labels, pairs


def check_bounds(row, candidate, rival):
    gain = rival-candidate
    for suffix, sample in [("", gain), ("_pct", 100*gain/rival)]:
        keys = [tail+suffix+level for tail, level in
                [("lower", "_97_5"), ("lower", "_95"), ("upper", "_95"), ("upper", "_97_5")]]
        np.testing.assert_allclose([row[k] for k in keys],
                                   np.quantile(sample, [.0125, .025, .975, .9875]), atol=1e-12)


def test_all_rows_with_direct_resampling(tmp_path):
    p, y, c, labels, groups, ref = inputs()
    path = tmp_path/"direct"
    report = scorer.score(path, p, y, c, labels, groups, ref)
    assert report == json.loads((path/"summary.json").read_text())
    assert report["schedules"] == [16384, 65536]
    with gzip.open(path/"comparisons.jsonl.gz", "rt") as f:
        rows = {(r["draws"], r["comparison"]): r for r in map(json.loads, f)}
    errors, names, spec = direct(p, y, labels)
    roster = np.unique(c)
    points = errors.mean(axis=(1, 2))
    omit = np.stack([errors[:, c != key].mean(axis=(1, 2)) for key in roster])
    field = json.loads((path/"field.json").read_text())
    assert names == field["names"]
    eligible = [i for i, pair in enumerate(spec) if "posterior" not in pair]
    subsets = dict(field=eligible, singles=[i for i in eligible if i < len(labels)],
                   pairs=[i for i in eligible if i >= len(labels)],
                   own_pairs=[i for i, pair in enumerate(spec) if "posterior" in pair and len(set(pair))==2])
    for key, group in groups.items():
        subsets["group:"+key] = [i for i in eligible if set(spec[i]) <= set(group)]
    assert field["groups"] == {"posterior": subsets}
    with np.load(path/"losses.npz") as packet:
        np.testing.assert_equal(packet["counts"], [2, 1, 3])
        np.testing.assert_allclose(packet["points"], points)
        np.testing.assert_allclose(packet["split_points"], errors.mean(1).T)
        np.testing.assert_allclose(packet["omissions"], omit)
        for k, key in enumerate(packet["group_name"]):
            ids = np.asarray(subsets[key])
            assert packet["winner_indices"][k] == ids[points[ids].argmin()]
            np.testing.assert_equal(packet["omission_indices"][:, k], ids[omit[:, ids].argmin(1)])
    assert len(rows) == report["rows"] == (len(names)-1+len(subsets))*2
    assert len(report["selected"]) == len(subsets)*2
    assert set(report["comparisons"]) == set(subsets) | (set(labels)-{"posterior"})
    comparisons = {name:[i] for i,name in enumerate(names) if name != "posterior"}
    for n, draws in enumerate(report["schedules"]):
        # Use repeated gene indices directly, collapsing duplicate random tuples for speed.
        samples = np.random.default_rng(689).choice(roster, (draws, len(roster)))
        unique, inverse = np.unique(samples, axis=0, return_inverse=True)
        sampled = []
        for sample in unique:
            take = np.concatenate([np.flatnonzero(c == chosen) for chosen in sample])
            sampled.append(errors[:, take].mean(axis=(1, 2)))
        losses = np.array(sampled)[inverse.reshape(-1)]
        assert len(set(losses[:, eligible].argmin(axis=1))) > 1
        for key, ids in {**comparisons, **subsets}.items():
            rec = rows[draws, key]
            if key in report["comparisons"]:
                assert rec == report["comparisons"][key][n]
            assert rec["rivals"] == len(ids)
            assert rec["model"] == "posterior"
            np.testing.assert_allclose(rec["gain"], min(points[ids])-points[2], atol=1e-14)
            np.testing.assert_allclose(rec["omissions"], omit[:, ids].min(axis=1)-omit[:, 2], atol=1e-14)
            check_bounds(rec, losses[:, 2], losses[:, ids].min(axis=1))
        experiment = report["reference"][n]
        assert experiment["winner"] == "zero" and experiment["model"] == "replicate"
        assert experiment["gain"] == .5 and experiment["lower_97_5"] == .5


def test_ties_and_reference_are_separate(tmp_path):
    p, y, c, labels, groups, ref = inputs(4)
    p.fill(0.)
    y.fill(0.)
    path = tmp_path/"tie"
    r = scorer.score(path, p, y, c, labels, groups, ref)
    assert r["trigger"] == [] and r["schedules"] == [16384]
    tied = r["comparisons"]["field"][0]
    assert tied["winner"] == "688.zero" and tied["undefined"] == 16384
    assert tied["gain_pct"] is None and tied["lower_pct_97_5"] is None
    assert r["reference"][0]["gain"] == -.5
    with pytest.raises(FileExistsError):
        scorer.score(path, p, y, c, labels, groups, ref)


def test_reference_does_not_change_forecast_field(tmp_path):
    p, y, c, labels, groups, ref = inputs(4)
    p[2] = -1.
    a = scorer.score(tmp_path/"a", p, y, c, labels, groups, ref)
    ref[:2] = 4.
    b = scorer.score(tmp_path/"b", p, y, c, labels, groups, ref)
    assert a["files"] == b["files"]
    assert a["comparisons"] == b["comparisons"]
    assert a["reference"] != b["reference"]
    contrast = b["reference"][0]
    np.testing.assert_allclose(contrast["omissions"], [.5, -.5, -7/6])
    samples = np.random.default_rng(689).choice(3, (16384, 3))
    expected = np.array([6., .5, 1.5])[samples].sum(1)/np.array([2, 1, 3])[samples].sum(1)
    check_bounds(contrast, expected, np.ones_like(expected))


def test_two_lab_rule(tmp_path):
    a = scorer.score(tmp_path/"a", *inputs(2))
    b = scorer.score(tmp_path/"b", *inputs(4))
    assert scorer.passes(a, b)
    assert scorer.passes(b, a, "integrated")
    assert scorer.passes(a, b, "group:legacy")
    for idx, key in enumerate(["gain", "lower_97_5", "omissions"]):
        bad = deepcopy(b)
        row = bad["comparisons"]["field"][idx%2]
        if key == "omissions":
            row[key][-1] = -1.e-12
        else:
            row[key] = 0.
        assert not scorer.passes(a, bad)
    with pytest.raises(ValueError):
        scorer.passes(a, a)
    bad = deepcopy(b)
    bad["comparisons"]["integrated"].pop()
    with pytest.raises(ValueError):
        scorer.passes(a, bad, "integrated")
    with pytest.raises(ValueError):
        scorer.passes(a, b, "unknown")
    p, y, c, labels, groups, ref = inputs(4)
    p[2] = -1.
    negative = scorer.score(tmp_path/"negative", p, y, c, labels, groups, ref)
    assert negative["schedules"] == [16384] and not scorer.passes(a, negative)


def test_invalid_inputs(tmp_path):
    p, y, c, labels, groups, ref = inputs()
    for change in [(0, p+.1), (0, p[:2]), (1, y*np.nan), (2, ["A"]*6), (2, ["", "B"]*3),
                   (3, labels[:3]+["group:x"]), (3, labels[:3]+["own_pairs"]),
                   (3, labels[:3]+["posterior"]), (3, ["688.zero","x","posterior","simple"]),
                   (4, {"other":["unknown"]}), (4, {"other":["posterior"]}),
                   (4, {"other":["simple", "simple"]}), (5, ref[:, 0]), (5, ref*np.nan)]:
        args = list(inputs())
        args[change[0]] = change[1]
        with pytest.raises(ValueError):
            scorer.score(tmp_path/"bad", *args)
    with pytest.raises(ValueError):
        scorer.score(tmp_path/"bad", *inputs(3))
    assert not (tmp_path/"bad").exists()
