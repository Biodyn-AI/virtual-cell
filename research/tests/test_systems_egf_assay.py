"""Study 853. Synthetic-only checks of structure, label arithmetic and information flow."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import systems_egf_assay as assay


def fixture(site):
    n = 4 if site == "Cleveland" else 8
    series = "GSE10" if n == 4 else "GSE20"
    samples = [f"GSM{i}" for i in range(n + 1)]
    header = '"ID_REF"\t' + "\t".join(f'"{s}"' for s in samples)
    tokens = [b'"probeA"', b'"unused"', b'probeB']
    text = (f'!Series_geo_accession\t"{series}"\n!Sample_geo_accession\t' + "\t".join(samples)
            + "\n!Sample_platform_id" + '\t"GPL01"' * (n + 1) + "\n!series_matrix_table_begin\n"
            + header + "\n").encode()
    for key in tokens:
        start = b'\t"-1.2e+1"\t.5\t+2\t0.' if key != b'"unused"' else b'\tbad' * 4
        text += key + start + b"\t4" * (n - 4) + b"\tnot-a-value\n"
    text += b"!series_matrix_table_end\n"
    spec = assay.Design(site=site, series=series, platform="GPL01", source={}, samples=samples,
                        columns=list(range(1, n + 1)), header=header.encode(), tokens=tokens, rows=np.array([0, 2]),
                        genes=np.array([0, 1]), chrom=np.array(["1", "2"]), standard=np.array([True, True]))
    return spec, text


def mocked(monkeypatch, changes=None, transform=None):
    specs, bodies = {}, {}
    for site in ("Cleveland", "Maryland"):
        spec, text = fixture(site)
        if changes and site == "Cleveland":
            text = changes(text)
        body = gzip.compress(text)
        if transform and site == "Cleveland":
            body = transform(body)
        specs[site] = replace(spec, source=dict(size=len(body), sha256=sha256(body).hexdigest()))
        bodies[site] = body
    monkeypatch.setattr(assay, "design", lambda: specs)
    return bodies


def test_only_designated_columns_and_probes(monkeypatch):
    pair = assay.read(mocked(monkeypatch, lambda text: text.replace(b"\n", b"\r\n")))
    for name, n in [("Cleveland", 4), ("Maryland", 8)]:
        a = pair[name]
        assert a.values.dtype == np.float64 and a.values.shape == (2, n)
        np.testing.assert_array_equal(a.values[:, :4], [[-12, .5, 2, 0]] * 2)
        np.testing.assert_array_equal(a.genes, [0, 1])


@pytest.mark.parametrize("old,new", [
    (b"GSE10", b"GSE11"), (b"!Series_geo_accession", b"!Series_title"),
    (b"!Sample_geo_accession", b"!Sample_title"), (b"GSM1\tGSM2", b"GSM2\tGSM1"),
    (b'"GSM1"', b'"GSM2"'), (b'"ID_REF"', b'ID_REF'), (b'GPL01', b'GPL02'),
    (b'!series_matrix_table_begin', b'!series_bad'), (b'!series_matrix_table_end', b''),
    (b'!series_matrix_table_end', b'!series_matrix_table_end\nextra'),
    (b'"probeA"', b'probeA'), (b'"unused"', b'"probeA"'), (b'probeB', b'changed'),
    (b'\tnot-a-value', b''), (b'\tnot-a-value', b'\t\tnot-a-value'),
    (b'\t.5\t', b'\tNA\t'), (b'\t.5\t', b'\tNaN\t'), (b'\t.5\t', b'\t-inf\t'),
    (b'\t.5\t', b'\t\t'), (b'\t.5\t', b'\t. 5\t'), (b'\t.5\t', b'\t1e999\t'),
    (b'\t.5\t', b'\t1e-999\t'), (b'\t.5\t', b'\t"5\t'), (b'\t.5\t', b'\t5_0\t')])
def test_conflicts_fail_closed(monkeypatch, old, new):
    with pytest.raises(ValueError):
        assay.read(mocked(monkeypatch, lambda text: text.replace(old, new)))


@pytest.mark.parametrize("transform", [lambda b: b[:-5], lambda b: b + b, lambda b: b + b"extra",
                                       lambda b: b[:-8] + bytes(8), lambda b: b"plain"])
def test_bad_stream(monkeypatch, transform):
    with pytest.raises(ValueError):
        assay.read(mocked(monkeypatch, transform=transform))


@pytest.mark.parametrize("mode", ["absent", "extra", "modified", "truncated", "swapped", "not_bytes"])
def test_both_pins_before_either_decoder(monkeypatch, mode):
    bodies = mocked(monkeypatch)
    body = bodies.pop("Maryland")
    if mode == "extra":
        bodies["Maryland"] = bodies["other"] = body
    elif mode == "modified":
        bodies["Maryland"] = b"!" + body[1:]
    elif mode == "truncated":
        bodies["Maryland"] = body[:-1]
    elif mode == "swapped":
        bodies["Maryland"], bodies["Cleveland"] = bodies["Cleveland"], body
    elif mode == "not_bytes":
        bodies["Maryland"] = bytearray(body)
    monkeypatch.setattr(assay, "_decode", lambda *_: pytest.fail("decompressed unverified source"))
    with pytest.raises(ValueError):
        assay.read(bodies)


def synthetic(site):
    genes = np.repeat(np.arange(12), [2, 3, 1] * 4)
    chrom = np.array(["4", "1", "2", "3", "8", "5", "6", "7", "Y", "X", "10", "9"])[genes]
    values = np.random.default_rng(133).integers(-3, 5, size=(len(genes), 4 if site == "Cleveland" else 8))
    return assay.Assay(site, genes, chrom, (genes % 3 != 2), values.astype(np.float64))


# Deliberately direct definition. Compute each gene's contribution before averaging.
def direct(a, train, test, groups):
    def probes(g):
        return a.values[a.genes == g]

    def percentile(value):
        return np.mean([np.mean((probes(g) < value) + .5 * (probes(g) == value), axis=0)
                        for g in train], axis=0)

    def label(g):
        p = np.median([percentile(value) for value in probes(g)], axis=0)
        return np.mean([p[egf].mean() - p[ctrl].mean() for ctrl, egf in groups])

    return [label(g) for g in train], [label(g) for g in test]


@pytest.mark.parametrize("site, panel, groups", [
    ("Cleveland", "main", [([0, 1], [2, 3])]),
    ("Cleveland", "omit_sample_0", [([1], [2, 3])]),
    ("Cleveland", "omit_sample_3", [([0, 1], [2])]),
    ("Maryland", "main", [([1], [0, 2]), ([3, 5], [4]), ([6], [7])]),
    ("Maryland", "matched", [([1], [2]), ([3], [4]), ([6], [7])]),
    ("Maryland", "omit_date_0", [([3, 5], [4]), ([6], [7])]),
    ("Maryland", "omit_date_2", [([1], [0, 2]), ([3, 5], [4])]),
    ("Maryland", "omit_sample_0", [([1], [2]), ([3, 5], [4]), ([6], [7])]),
    ("Maryland", "omit_sample_5", [([1], [0, 2]), ([3], [4]), ([6], [7])])])
def test_naive_equal_gene_weight_and_date_means(site, panel, groups):
    a = synthetic(site)
    train, test = np.array([0, 1, 2, 4, 5, 6]), np.array([3, 7])
    visible, truth = assay.split(a, panel, train, test)
    reference, expected = direct(a, train, test, groups)
    np.testing.assert_allclose(visible["y"], reference, rtol=0, atol=2e-15)
    np.testing.assert_allclose(truth["y"], expected, rtol=0, atol=2e-15)


def test_train_alone_determines_reference_even_in_nested_subsets():
    a = synthetic("Maryland")
    train, test = np.array([0, 2, 4]), np.array([1, 3, 5])
    before, held = assay.split(a, "main", train, test)
    other = a.values.copy()
    other[~np.isin(a.genes, np.r_[train, test])] = -10000
    _, check = assay.split(replace(a, values=other), "main", train, test)
    np.testing.assert_array_equal(check["y"], held["y"])
    other[~np.isin(a.genes, train)] = 9999
    after, changed = assay.split(replace(a, values=other), "main", train, test)
    np.testing.assert_array_equal(before["y"], after["y"])
    assert np.any(held["y"] != changed["y"])
    monotone = replace(a, values=np.exp(a.values + np.arange(8)))
    again, same = assay.split(monotone, "main", train, test)
    np.testing.assert_array_equal(again["y"], before["y"])
    np.testing.assert_array_equal(same["y"], held["y"])


def test_standard_excludes_nonstandard_probes_and_recomputes():
    a = synthetic("Maryland")
    standard = a.standard.copy()
    standard[0] = False
    train, test = np.array([0, 1, 4]), np.array([3, 6])
    visible, truth = assay.split(replace(a, standard=standard), "standard", train, test)
    trimmed = replace(a, genes=a.genes[standard], values=a.values[standard])
    expected = direct(trimmed, train, test, [([1], [0, 2]), ([3, 5], [4]), ([6], [7])])
    np.testing.assert_allclose(visible["y"], expected[0], atol=2e-15)
    np.testing.assert_allclose(truth["y"], expected[1], atol=2e-15)


@pytest.mark.parametrize("panel,train,test", [
    ("main", [2, 1], [0]), ("main", [1, 1], [0]), ("main", [0, 2], [2]),
    ("main", [2], [3, 1]), ("main", [], [1]), ("main", [1], []), ("main", [1.5], [2]),
    ("main", [0], [100]), ("standard", [0, 2], [1]), ("omit_sample_1", [0], [1]),
    ("omit_sample_6", [0], [1]), ("omit_date_3", [0], [1]), ("unknown", [0], [1])])
def test_invalid_query(panel, train, test):
    with pytest.raises(ValueError):
        assay.split(synthetic("Maryland"), panel, np.array(train), np.array(test))


def test_all_panels_and_original_four_folds(tmp_path):
    pair = {site: synthetic(site) for site in ("Cleveland", "Maryland")}
    root = tmp_path / "synthetic"
    issued = assay.issue(pair, root)
    assert issued["synthetic"] and not issued["measurements_authorized"]
    assert issued == json.loads((root / "issued.json").read_text())
    assert len(issued["visible"]) == len(issued["truth"]) == (6 + 10) * 4
    for name, pin in issued["visible"].items():
        site, panel, fold = name.split("/")
        assert pin == sha256((root / "visible" / name).read_bytes()).hexdigest()
        assert issued["truth"][name] == sha256((root / "truth" / name).read_bytes()).hexdigest()
        with np.load(root / "visible" / name, allow_pickle=False) as v, np.load(root / "truth" / name) as t:
            assert set(v.files) == {"train", "test", "y"} and set(t.files) == {"test", "y"}
            assert v["train"].dtype == v["test"].dtype == np.int64
            assert v["y"].dtype == t["y"].dtype == np.float64
            assert np.isfinite(v["y"]).all() and np.isfinite(t["y"]).all()
            assert np.array_equal(v["test"], t["test"])
            assert len(v["y"]) == len(v["train"]) and len(t["y"]) == len(t["test"])
            groups = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 3, 2, 1])
            keep = np.arange(12) % 3 != 2 if panel == "standard" else np.ones(12, bool)
            np.testing.assert_array_equal(v["test"], np.flatnonzero((groups == int(fold[4])) & keep))
            np.testing.assert_array_equal(v["train"], np.flatnonzero((groups != int(fold[4])) & keep))
    with pytest.raises(FileExistsError):
        assay.issue(pair, root)


def test_bad_pair_does_not_issue(tmp_path):
    left, right = synthetic("Cleveland"), synthetic("Maryland")
    for other in ({"Cleveland": left}, {"Cleveland": right, "Maryland": left},
                  {"Cleveland": left, "Maryland": replace(right, chrom=np.full(len(right.genes), "4"))},
                  {"Cleveland": left, "Maryland": replace(right, values=right.values[:, :-1])},
                  {"Cleveland": left, "Maryland": replace(right, values=right.values * np.nan)}):
        with pytest.raises(ValueError):
            assay.issue(other, tmp_path / "failed")
        assert not (tmp_path / "failed/issued.json").exists()


@pytest.mark.parametrize("site", ["Cleveland", "Maryland"])
def test_all_omissions_are_inert(site):
    a = synthetic(site)
    train, test = np.arange(6), np.arange(6, 12)
    dates = [[0, 1, 2], [3, 4, 5], [6, 7]]
    for panel in assay.panels(site):
        if panel in ("standard", "main"):
            continue
        indices = ([0, 5] if panel == "matched" else dates[int(panel[-1])]
                   if panel.startswith("omit_date") else [int(panel[-1])])
        changed = a.values.copy()
        changed[:, indices] = 50
        for before, after in zip(assay.split(a, panel, train, test),
                                 assay.split(replace(a, values=changed), panel, train, test)):
            np.testing.assert_array_equal(before["y"], after["y"])


def test_ties_and_nonfinite_observation():
    a = synthetic("Cleveland")
    train, test = np.array([3]), np.array([4])
    values = np.ones_like(a.values)
    visible, truth = assay.split(replace(a, values=values), "main", train, test)
    assert visible["y"].item() == truth["y"].item() == 0
    values[a.genes == 3, 1] = np.nan
    with pytest.raises(ValueError):
        assay.split(replace(a, values=values), "main", train, test)


def test_synthetic_rehearsal_never_reads_bodies(tmp_path, monkeypatch):
    bases = {site: synthetic(site) for site in ("Cleveland", "Maryland")}
    monkeypatch.setattr(assay, "design", lambda: bases)
    monkeypatch.setattr(assay, "read", lambda *_: pytest.fail("unexpected assay access"))
    report = assay.rehearse(tmp_path / "synthetic")
    assert report["synthetic"] and len(report["truth"]) == 64


def test_repeated_folds_hide_every_test_chromosome():
    for site in ("Cleveland", "Maryland"):
        a = synthetic(site)
        _, _, groups, _ = assay._axes(a)
        for k in range(4):
            train = np.flatnonzero(groups != k)
            test = np.flatnonzero(groups == k)
            altered = a.values.copy()
            altered[np.isin(a.genes, test)] = np.linspace(300., -1000., a.values.shape[1])
            before = assay.split(a, "main", train, test)[0]
            after = assay.split(replace(a, values=altered), "main", train, test)[0]
            assert before["y"].tobytes() == after["y"].tobytes()
