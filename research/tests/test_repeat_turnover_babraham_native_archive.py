import hashlib
import json

import pytest
from repeat_turnover_babraham_native_archive import acquire


def test_late_byte_archive_uses_only_registered_three_runs_and_refuses_early_overlap(
    tmp_path, monkeypatch
):
    groups = {
        "6": dict(zip("ABC", ["E1", "E2", "E3"], strict=True)),
        "24": dict(zip("ABC", ["L1", "L2", "L3"], strict=True)),
    }
    calls = []

    def transfer(item, transport):
        path, metadata = item
        assert transport == "https"
        assert metadata == {"bytes": 2, "url": "https://example.org/" + path.name}
        content = path.name.encode()
        path.write_bytes(content)
        path.with_name(path.name + ".sha256").write_text(
            hashlib.sha256(content).hexdigest()
        )
        calls.append(path.name)

    monkeypatch.setattr("repeat_turnover_babraham_native_archive.fetch", transfer)
    p = tmp_path / "registration.json"
    plan = {
        "raw": {
            g: {"bytes": 2, "ftp": "ftp://example.org/" + g, "accession": g}
            for g in groups["24"].values()
        },
        "physical_runs": groups,
    }
    p.write_text(json.dumps(plan))
    acquire(tmp_path)
    assert calls == ["L1", "L2", "L3"]
    assert (tmp_path / "sealed_24h_source/byte_inventory.json").exists()
    plan["physical_runs"]["24"]["B"] = "E1"
    p.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        acquire(tmp_path)
    assert len(calls) == 3


def test_original_ebi_alias_reuses_the_same_range_cache_after_an_unavailable_host(
    tmp_path, monkeypatch
):
    import requests
    from repeat_turnover_babraham_native_archive import receive

    calls = []

    def fetch_once(item, transport):
        calls.append(item)
        if len(calls) == 1:
            raise requests.ConnectionError("unavailable original host")

    monkeypatch.setattr("repeat_turnover_babraham_native_archive.fetch", fetch_once)
    source = {
        "ftp": "ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2026/07/PXD053697/Human-03_DIA.raw",
        "bytes": 33,
    }
    target = tmp_path / "Human-03_DIA.raw"
    receive(target, source)
    assert calls[0][0] == calls[1][0] == target
    assert calls[1][1] == {
        "url": "https://ftp.ebi.ac.uk/pride/data/archive/2026/07/PXD053697/Human-03_DIA.raw",
        "bytes": 33,
    }


def test_small_range_recovery_keeps_original_cache_and_checks_publisher_size(tmp_path, monkeypatch):
    from repeat_turnover_babraham_native_archive import small_range_blocks
    full = b"0123456789"
    requested = []

    def source(url, lo, hi, total=None):
        requested.append((lo,hi))
        return full[lo:hi+1], len(full)

    def save(path, size, read):
        assert path == tmp_path/"x.raw" and size == len(full)
        assert read(1,8) == full[1:9]

    monkeypatch.setattr("repeat_turnover_babraham_native_archive.source_bytes",source)
    monkeypatch.setattr("repeat_turnover_babraham_native_archive.download_parts",save)
    small_range_blocks(tmp_path/"x.raw",{"bytes":len(full),"ftp":"ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2026/x.raw"},3)
    assert requested[1:] == [(1,3),(4,6),(7,8)]
