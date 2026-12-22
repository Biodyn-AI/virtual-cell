"""Study 709. Synthetic tests only, independent direct enumeration."""
import gzip
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import systems_polysomes_context_score as scorer


def inputs():
    names = ["zero", "704.recruitment", "other", "integrated", "696.joint", "rna", "smooth"]
    groups = {"exogenous": ["zero", "704.recruitment", "other"],
              "original": ["696.joint", "rna", "zero"], "technical": ["smooth", "rna"]}
    rng = np.random.default_rng(709)
    predictions = rng.normal(size=(len(names), 8, 3))
    predictions[0] = 0.
    target = rng.normal(size=(8, 3))
    chromosomes = np.array(["2", "2", "2", "2", "10", "10", "X", "1"])
    return predictions, target, chromosomes, names, groups


def rows(output):
    with gzip.open(output/"comparisons.jsonl.gz", "rt") as f:
        return {(r["draws"], r["model"], r["comparison"]): r for r in map(json.loads, f)}


def naive(predictions, target, names):
    mixtures = [x for x in predictions]
    labels = names.copy()
    specs = [(name, name) for name in names]
    for i, j in combinations(range(len(names)), 2):
        for weight in (1, 2, 3):
            mixtures.append((predictions[i]*weight+predictions[j]*(4-weight))/4)
            labels.append(f"{weight*25}%:{names[i]}+{names[j]}")
            specs.append((names[i], names[j]))
    return np.abs(np.stack(mixtures)-target), labels, specs


def test_score_matches_direct_full_enumeration(tmp_path):
    p, y, chrom, names, groups = inputs()
    output = tmp_path/"test"
    report = scorer.score(output, p, y, chrom, names, groups)
    assert report == json.loads((output/"summary.json").read_text())
    actual = rows(output)
    absolute, labels, specs = naive(p, y, names)
    full = absolute.mean(axis=(1, 2))
    field = json.loads((output/"field.json").read_text())
    assert labels == field["names"]
    roster = np.unique(chrom)
    omit = np.stack([absolute[:, chrom != key].mean(axis=(1, 2)) for key in roster])
    with np.load(output/"losses.npz", allow_pickle=False) as g:
        np.testing.assert_equal(g["chromosomes"], roster)
        np.testing.assert_equal(g["counts"], [1, 2, 4, 1])
        np.testing.assert_allclose(g["points"], full)
        np.testing.assert_allclose(g["split_points"], absolute.mean(axis=1).T)
        np.testing.assert_allclose(g["omissions"], omit)
        for k, (model, tag) in enumerate(zip(g["group_model"], g["group_name"], strict=True)):
            ids = np.asarray(field["groups"][model][tag])
            assert g["winner_indices"][k] == ids[full[ids].argmin()]
            np.testing.assert_equal(g["omission_indices"][:, k], ids[omit[:, ids].argmin(axis=1)])

    # Directly sample repeated gene positions on the same chromosome draws.
    choice = np.random.default_rng(689).integers(4, size=(16384, 4))
    losses = np.empty((len(choice), len(labels)))
    lookup = {name: np.flatnonzero(chrom == name) for name in roster}
    for k, sample in enumerate(choice):
        genes = np.concatenate([lookup[name] for name in roster[sample]])
        losses[k] = absolute[:, genes].mean(axis=(1, 2))

    for model, subset in [("integrated", names), ("704.recruitment", groups["exogenous"]),
                          ("696.joint", groups["original"])]:
        m = names.index(model)
        eligible = set(subset)-{model}
        ids = [i for i, pair in enumerate(specs) if set(pair) <= eligible]
        own = [i for i, pair in enumerate(specs) if model in pair and len(set(pair)) == 2
               and set(pair) <= set(subset)]
        f = field["groups"][model]
        assert f["field"] == ids and f["own_pairs"] == own
        assert set(f["singles"]) | set(f["pairs"]) == set(ids)
        assert not set(f["singles"]) & set(f["pairs"])
        for i in set(ids) | set(own) | (set(range(len(names)))-{m}):
            rec = actual[16384, model, labels[i]]
            assert rec["rivals"] == 1
            np.testing.assert_allclose(rec["omissions"], omit[:, i]-omit[:, m], atol=1e-14)
        for tag, idx in f.items():
            rec = actual[16384, model, tag]
            assert rec["winner"] == labels[idx[full[idx].argmin()]]
            np.testing.assert_allclose(rec["omissions"], omit[:, idx].min(axis=1)-omit[:, m], atol=1e-14)
            gain = losses[:, idx].min(axis=1)-losses[:, m]
            for suffix, values in [("", gain), ("_pct", 100*gain/losses[:, idx].min(axis=1))]:
                bounds = np.quantile(values, [.0125, .025, .975, .9875])
                keys = [f"lower{suffix}_97_5", f"lower{suffix}_95",
                        f"upper{suffix}_95", f"upper{suffix}_97_5"]
                np.testing.assert_allclose([rec[k] for k in keys], bounds, atol=1e-12)
    assert len(set(losses[:, field["groups"]["integrated"]["field"]].argmin(axis=1))) > 1


@pytest.mark.parametrize("positive", ["integrated", "704.recruitment", "696.joint", None])
def test_repeat_and_zero_error_rules(tmp_path, positive):
    p, y, chrom, names, groups = inputs()
    y.fill(0.)
    p.fill(1.)
    if positive:
        p[names.index(positive)] = 0.
    output = tmp_path/"repeat"
    report = scorer.score(output, p, y, chrom, names, groups)
    schedule = [16384, 65536] if positive in ("integrated", "704.recruitment") else [16384]
    assert report["schedules"] == schedule
    records = rows(output)
    for n in schedule:
        assert (n, "integrated", "field") in records
        if positive:
            rival = "integrated" if positive != "integrated" else "696.joint"
            item = records[n, rival, positive]
            assert item["undefined"] == n and item["gain_pct"] is None
            assert item["lower_pct_95"] is None and item["upper_pct_97_5"] is None
            assert item["lower_95"] == -1.
        else:
            assert records[n, "integrated", "field"]["winner"] == names[0]
    with pytest.raises(FileExistsError):
        scorer.score(output, p, y, chrom, names, groups)


def test_reorders_preserve_nominee_loss(tmp_path):
    p, y, chrom, names, groups = inputs()
    losses = []
    for k in range(2):
        output = tmp_path/str(k)
        scorer.score(output, p, y, chrom, names, groups)
        rows_here = rows(output)
        losses.append([rows_here[16384, model, "field"]["gain"]
                       for model in ["696.joint", "704.recruitment", "integrated"]])
        names = names[::-1]
        p = p[::-1]
    np.testing.assert_allclose(*losses)


def test_guardrails(tmp_path):
    p, y, chrom, names, groups = inputs()
    for args in [(p, y*np.nan, chrom, names, groups), (p, y, ["X"]*len(y), names, groups),
                 (p, y, chrom, names, {"original": names}), (p, y, chrom, names, dict(groups, broken=["none"])),
                 (p, y[:, :2], chrom, names, groups), (p, y, chrom, ["zero"]*len(names), groups),
                 (p, y, chrom, names, dict(groups, original=["rna", "zero"])),
                 (p, y, chrom, names, dict(groups, exogenous=["zero", "704.recruitment", "integrated"]))]:
        with pytest.raises(ValueError):
            scorer.score(tmp_path/"invalid", *args)
        assert not (tmp_path/"invalid").exists()
