"""Study 759. Small artificial inputs. The USB replay checks the complete pinned metadata."""
import gzip
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import systems_serum_fixture as fixture
from scripts import systems_serum_reader as reader
from scripts import systems_serum_roster as roster


@pytest.fixture
def local(monkeypatch):
    n = 64
    genes = tuple(f"G{j:03}" for j in range(n))
    ids = {f"ENSG{j:011}":j for j in range(n-1)}
    axis = SimpleNamespace(genes=genes, chromosome=tuple(str(1+j%4) for j in range(n)), stable=ids)
    monkeypatch.setattr(roster, "reference", lambda: axis)
    columns = [25, 26, 13, 14, 21, 22, 9, 10]
    spec = {"Trento":{"trento":{"header":[f"label{j}" for j in range(27)],
                             "slots":dict(zip(np.ndindex(2, 2, 2), columns, strict=True))}},
            "Karolinska":{}}
    for hi, poly, k in np.ndindex(2, 2, 4):
        name = f"synthetic-file-{k}-{hi}-{poly}"
        spec["Karolinska"][name] = dict(header=[name]+[f"k{j}" for j in range(7)],
                                          slots={(hi,poly,k):7})
    monkeypatch.setattr(reader, "specification", lambda: spec)
    return axis, spec


@pytest.mark.parametrize("site", ["Trento", "Karolinska"])
def test_synthetic_regimes(site):
    n = 2048
    v = fixture.raw(site, n)
    assert v.shape == (n, 2, 2, len(reader.REPS[site]))
    assert np.isfinite(v).all() and (v >= 0).all()
    assert ((v % 1) == 0).all() == (site == "Karolinska")
    empty = (v == 0).all(axis=(1, 2, 3))
    full = (v > 0).all(axis=(1, 2, 3))
    assert .1 < empty.mean() < .4
    assert full.mean() > .35 and (~(empty | full)).mean() > .1
    assert len(set(map(tuple, v.reshape(n, -1).T))) == v.shape[-1]*4
    np.testing.assert_equal(v, fixture.raw(site, n))


def test_api_is_reparsed_and_independently_permuted(local, monkeypatch):
    axis, spec = local
    seen = []
    original = reader.parse_site
    def capture(site, payloads):
        seen.append(site)
        assert set(payloads) == set(spec[site])
        for url, raw in payloads.items():
            body = gzip.decompress(raw).decode().splitlines()
            assert body[0].split("\t") == spec[site][url]["header"]
        return original(site, payloads)
    monkeypatch.setattr(reader, "parse_site", capture)
    both = fixture.packets()
    assert set(both) == set(seen) == set(spec) and len(seen) == 2
    assert not np.array_equal(both["Trento"]["gene_id"], both["Karolinska"]["gene_id"])
    orders = []
    for site, packet in both.items():
        assert set(packet) == {"gene_id", "gene_name", "chromosome", "values"}
        indices = np.array([axis.genes.index(g) for g in packet["gene_name"]])
        orders.append(indices)
        np.testing.assert_equal(np.sort(indices), np.arange(len(axis.genes)))
        np.testing.assert_equal(packet["values"], fixture.raw(site, len(axis.genes))[indices])
        assert all(g.split(".")[0] in axis.stable for g in packet["gene_id"][indices<63])
    assert not np.array_equal(*orders)


def test_deterministic_streams_and_labels(local):
    axis, spec = local
    for site in spec:
        first = fixture.payloads(site, spec[site], axis)
        assert first == fixture.payloads(site, spec[site], axis)
    with pytest.raises(ValueError):
        fixture.raw("other", 80)
