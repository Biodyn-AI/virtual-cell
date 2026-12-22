import numpy as np
import pytest

from scripts import systems_oxygen_roster as roster
from scripts import systems_serum_roster as serum


def stable(n):
    return f"ENSG{n:011d}"


@pytest.fixture()
def ref():
    genes = ("AA", "BB", "CC", "DD", "EE", "FF", "GG")
    records = [dict(symbol=g, hgnc_id=f"HGNC:{i}", status="Approved", ensembl_gene_id=stable(i),
                    entrez_id=str(100+i), prev_symbol="", alias_symbol="")
               for i, g in enumerate((*genes, "NC1", "NC2"), 1)]
    records[0]["prev_symbol"] = "OLD_A"
    records[1]["alias_symbol"] = "OLD_B"
    records[-2].update(alias_symbol="CC|OLD_B", ensembl_gene_id=stable(5), entrez_id="106")
    records[-1].update(status="Entry Withdrawn", alias_symbol="AA", entrez_id="101")
    base = serum.catalog(genes, [r["hgnc_id"] for r in records[:7]],
                         [r["ensembl_gene_id"] for r in records[:7]],
                         ("1", "X", "MT", "4", "5", "Y", "unplaced"), records)
    return roster.catalog(base, records)


def packet(*labels, site="Barcelona"):
    parts = [row.split(",") if site == "Barcelona" and "," in row else [row, "", ""]
             for row in labels]
    return dict(gene_id=[r[0] for r in parts], gene_name=[r[1] for r in parts],
                gene_type=[r[2] for r in parts], raw_label=list(labels))


def match(ref, *labels, site="Barcelona"):
    assigned, report = roster.match_site(site, packet(*labels, site=site), ref)
    assert len(assigned) + sum(report["rejected"].values()) == report["input"] == len(labels)
    return assigned


def test_disjoint_formats_and_alias_checks(ref):
    assert roster.FIELDS == ("gene_id", "gene_name", "gene_type", "raw_label")
    assert match(ref, stable(1)+".1,OLD_A,protein_coding", " 102 , BB ,protein coding",
                 "103,CC,protein-coding", "DD", "EE,-,NA", "FF,.,", "GG") == {
                     0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    assert match(ref, "AA", "102", stable(3)+".8", site="Karolinska") == {0: 0, 1: 1, 2: 2}
    assert match(ref, "101,"+stable(1)+".13,NA", stable(4)+",104,") == {0: 0, 3: 1}


@pytest.mark.parametrize("bad", [
    "00101", "101.0", "0", "101;102", "OLD_A", "AA.1", "aa", "CC", "106", stable(5),
    "GG", "local,AA,protein_coding", "101,BB,", "102,OLD_B,", "101,AA,lncRNA",
    stable(1)+".3.1,AA,", stable(1)+"_PAR_Y,AA,", "101,AA;AA,", "101,unknown,",
])
def test_bad_keys_are_never_rescued(ref, bad):
    assert match(ref, bad) == {}


@pytest.mark.parametrize("other", [
    "101", " AA ", stable(1)+".7", "AA,BB,other", "x"+stable(1)+"y", "101.00",
    "00101", "prefix:AA", "AA;bad", "one/101", "AA+BB", "z|AA", "101 missing",
])
def test_repeated_gene_even_before_quality_checks(ref, other):
    assert match(ref, stable(1), other, "DD") == {3: 2}


def test_mixed_karolinska_key_never_split_for_assignment(ref):
    assert match(ref, "AA", "BB", "AA,102", "DD", site="Karolinska") == {3: 3}


def test_stable_syntax_does_not_fall_back_to_historical_alias(ref):
    # Some real HGNC aliases are decimal strings also held by unrelated Entrez IDs.
    ref.names.update({"102": {"AA"}, stable(2): {"AA"}})
    assert match(ref, "101,102,") == {}
    assert match(ref, "101,"+stable(2)+",") == {}


@pytest.mark.parametrize("chromosome", ["M", "chr1", "3:3-4", "23"])
def test_only_canonical_atlas_chromosome_labels(ref, chromosome):
    ref.chromosome = (chromosome,) + ref.chromosome[1:]
    assert match(ref, "101") == {}


@pytest.mark.parametrize("bad", [
    dict(values=np.zeros((1, 2, 2, 2))), dict(raw_label=["AA,,"]), dict(gene_name=["changed"]),
    dict(gene_type=[1]), dict(gene_id=[101]), dict(gene_id=np.array([["AA"]])),
    dict(gene_id="AA"), dict(gene_type=[]), dict(gene_id=["AA", "BB"]),
])
def test_reader_schema(ref, bad):
    source = packet("101")
    with pytest.raises(ValueError):
        roster.match_site("Barcelona", {**source, **bad}, ref)


def test_wrong_site_or_split(ref):
    with pytest.raises(ValueError):
        roster.match_site("Karolinska", packet("AA,AA,protein_coding"), ref)
    with pytest.raises(ValueError):
        roster.match_site("Barcelona", packet("AA,BB", site="Karolinska"), ref)
    with pytest.raises(ValueError):
        roster.resolve(dict(Trento={}, Karolinska={}))


def test_order_counts_and_thresholds(ref, monkeypatch):
    monkeypatch.setattr(roster, "reference", lambda: ref)
    p = dict(Barcelona=packet("DD", stable(1)+".1,AA,", "CC", "BB", "AA,bad,lost"),
             Karolinska=packet("BB", "101", "104", site="Karolinska"))
    with pytest.raises(ValueError, match="common=2"):
        roster.resolve(p)
    monkeypatch.setattr(roster, "MIN_GENES", 2)
    with pytest.raises(ValueError, match="chromosomes=2"):
        roster.resolve(p)
    monkeypatch.setattr(roster, "MIN_CHROMOSOMES", 2)
    resolved = roster.resolve(p)
    assert resolved["coverage"] == dict(Barcelona=2, Karolinska=3)
    assert resolved["diagnostics"]["Barcelona"]["rejected"]["repeated_id"] == 2
    assert resolved["common"].dtype == np.int64
    for v in resolved["rows"].values():
        assert v.dtype == np.int64
    np.testing.assert_array_equal(resolved["common"], [1, 3])
    np.testing.assert_array_equal(resolved["rows"]["Barcelona"], [3, 0])
    np.testing.assert_array_equal(resolved["rows"]["Karolinska"], [0, 2])
