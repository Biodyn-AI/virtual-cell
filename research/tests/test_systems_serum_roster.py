import numpy as np
import pytest

from scripts import systems_serum_roster as roster


def stable(n):
    return f"ENSG{n:011d}"


def entry(i, symbol, **updates):
    return dict(dict(hgnc_id=f"HGNC:{i}", symbol=symbol, status="Approved",
                     ensembl_gene_id=stable(i), prev_symbol="", alias_symbol=""), **updates)


@pytest.fixture()
def ref():
    records = [entry(1, "AA", prev_symbol="A_OLD"), entry(2, "BB", alias_symbol="B_OLD"),
               entry(3, "CC"), entry(4, "DD"), entry(5, "EE"),
               entry(6, "NONCODING", alias_symbol="CC|B_OLD", ensembl_gene_id=stable(5))]
    rows = records[:5]
    return roster.catalog([r["symbol"] for r in rows], [r["hgnc_id"] for r in rows],
                          [r["ensembl_gene_id"] for r in rows], ["1", "2", "X", "MT", "4"], records)


def packet(*rows):
    return dict(zip(("gene_id", "gene_name", "chromosome"), zip(*rows, strict=True), strict=True))


def match(ref, *rows):
    selected, info = roster.match_site(packet(*rows), ref)
    assert len(selected) + sum(info["rejected"].values()) == info["input"] == len(rows)
    return selected, info["mode"]


def test_stable_and_ownership(ref):
    assert match(ref, (stable(1)+".2", "A_OLD", "chr1:0-800"),
                 (stable(2), ".", "chr2;2"), (stable(3), "CC", "chrX"),
                 (stable(4), "DD;DD", "chrM;MT"), (stable(5), "EE", "4")) == (
                     {0: 0, 1: 1, 2: 2, 3: 3}, "ensembl")


@pytest.mark.parametrize("name", ["BB", "A_OLD;AA", "B_OLD", "aa", "mystery", stable(2)])
def test_wrong_or_ambiguous_names(ref, name):
    assert match(ref, (stable(1), name, "1")) == ({}, "ensembl")


def test_stable_duplicate_even_if_one_unusable(ref):
    assert match(ref, (stable(1)+".1", "AA", "1"), (stable(1)+".2", "DD", "8"),
                 (stable(2), "BB", "2"), (stable(2)+","+stable(3), "CC", "X"),
                 ("local", "DD", "MT")) == ({}, "ensembl")


@pytest.mark.parametrize("bad", ["chr2", "chr1;chrX", "", "1:82-4", "1_2", "1:5",
                                  "chr1;", "chr1_KI270706v1_random", "chr1:-1-9"])
def test_chromosome_check(ref, bad):
    assert match(ref, (stable(1), "AA", bad)) == ({}, "ensembl")


@pytest.mark.parametrize("bad", [stable(1)+".xx", stable(1)+"_PAR_Y", "x"+stable(1), stable(1)+".1.3"])
def test_any_recognizable_token_blocks_fallback(ref, bad):
    assert match(ref, (bad, "AA", "1"), ("other", "BB", "2")) == ({}, "ensembl")


def test_fallback_strict_ownership(ref):
    assert match(ref, ("L1", "AA", "1"), ("L2", "B_OLD", "2"), ("L3", "CC", "X"),
                 ("L4", "DD", "chrMT:1-1"), ("AA", "EE", "4")) == ({0: 0, 3: 3}, "symbol")
    assert match(ref, ("X1", "AA", "1"), ("X2", "AA", "2"), ("X3", "DD", "M"),
                 ("X3", "BB", "2")) == ({}, "symbol")


def test_intersection_order_and_gates(monkeypatch, ref):
    monkeypatch.setattr(roster, "reference", lambda: ref)
    p = dict(Trento=packet((stable(4), "DD", "M"), (stable(1), "AA", "1")),
             Karolinska=packet(("local1", "AA", "1"), ("local2", "BB", "2"), ("local3", "DD", "MT")))
    with pytest.raises(ValueError, match="common=2"):
        roster.resolve(p)
    monkeypatch.setattr(roster, "MIN_GENES", 2)
    with pytest.raises(ValueError, match="chromosomes=2"):
        roster.resolve(p)
    monkeypatch.setattr(roster, "MIN_CHROMOSOMES", 2)
    resolved = roster.resolve(p)
    assert resolved["coverage"] == dict(Trento=2, Karolinska=3)
    assert resolved["common"].dtype == np.int64
    np.testing.assert_array_equal(resolved["common"], [0, 3])
    np.testing.assert_array_equal(resolved["rows"]["Trento"], [1, 0])
    np.testing.assert_array_equal(resolved["rows"]["Karolinska"], [0, 2])


@pytest.mark.parametrize("update", [dict(counts=[0]), dict(gene_id=[1]), dict(gene_name=[None]),
                                    dict(gene_name=[["AA"]]), dict(chromosome="1"),
                                    dict(chromosome=["1", "2"]), dict(gene_id=[])])
def test_reject_nontechnical_or_invalid_input(ref, update):
    p = packet((stable(1), "AA", "1"))
    with pytest.raises(ValueError):
        roster.match_site({**p, **update}, ref)


def test_wrong_input_sites():
    with pytest.raises(ValueError):
        roster.resolve({"Trento": {}, "Other": {}})


def test_cross_reference_conflict():
    with pytest.raises(ValueError):
        roster.catalog(["AA"], ["HGNC:2"], [stable(1)], ["1"], [entry(1, "AA")])
