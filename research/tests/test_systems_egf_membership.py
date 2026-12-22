"""Study 848. No network or assay files. Body fields are deliberately arbitrary bytes."""
from email.message import Message
import gzip
from hashlib import sha256
from io import BytesIO
import json
import pytest
from scripts import systems_egf_membership as gate


SPEC = dict(series="GSE9", ids=["GSM1", "GSM2"], rows=2)
KEYS = {b"probe-A", b"probe-B", b"probe-C"}
HEADER = b'"ID_REF"\t"GSM2"\t"GSM1"'
TEXT = (b'!Series_title\t"example"\n!Series_geo_accession\t"GSE9"\n'
        b'!Sample_geo_accession\t"GSM2"\t"GSM1"\n!Sample_title\tb\ta\n'
        b'!series_matrix_table_begin\n' + HEADER + b'\n'
        b'"probe-B"\t\xff\x00SECRET\tNOT_A_NUMBER\nprobe-A\t\t"%!"\n'
        b'!series_matrix_table_end\n\n')
URL = "https://example.org/a.gz"


def packet(body):
    headers = Message()
    headers.add_header("Content-Length", str(len(body)))
    headers.add_header("Last-Modified", "Tue, 01 Jan 2008 00:00:00 GMT")
    stream = BytesIO(body)
    stream.status, stream.url, stream.headers = 200, URL, headers
    return stream


def parse(text, **options):
    return gate.scan(packet(gzip.compress(text)), URL, SPEC, KEYS, **options)


@pytest.mark.parametrize("chunk", [1, 2, 5, 37, 128, 4096])
@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_keys_and_header_only(chunk, eol):
    body = gzip.compress(TEXT.replace(b"\n", eol))
    report = gate.scan(packet(body), URL, SPEC, KEYS, chunk=chunk)
    assert report["probe_tokens"] == ['"probe-B"', "probe-A"]
    assert report["samples"] == ["GSM2", "GSM1"]
    assert report["header"] == HEADER.decode()
    assert report["source"] == dict(url=URL, size=len(body), sha256=sha256(body).hexdigest(),
                                    modified="Tue, 01 Jan 2008 00:00:00 GMT", etag=None)
    assert set(report) == {"probe_tokens", "header", "samples", "source"}
    assert "SECRET" not in json.dumps(report)


def test_values_have_no_effect_on_membership():
    one = parse(TEXT)
    other = parse(TEXT.replace(b'NOT_A_NUMBER', b'!series_matrix_table_end' * 2000).replace(b'\xff\x00SECRET', b''))
    assert one.pop("source") != other.pop("source")
    assert one == other


@pytest.mark.parametrize("old,new", [
    (b"GSE9", b"GSE1"), (b"!Series_geo_accession", b"!Series_title"),
    (b"!Sample_geo_accession", b"!Sample_title"),
    (b"!Series_title", b"!Series_geo_accession"),
    (b"!Sample_title", b"!Sample_geo_accession"),
    (b'"GSM2"\t"GSM1"', b'"GSM2"\t"GSM2"'),
    (b'!series_matrix_table_begin', b'!other'), (b'!series_matrix_table_end', b''),
    (b'!series_matrix_table_end', b'!series_matrix_table_end\nextra'),
    (HEADER, b'"ID_REF"\t"GSM1"\t"GSM2"'), (HEADER, b'ID_REF\tGSM2'),
    (HEADER, b'ID_REF\tGSM2\tGSM1\tGSM3'), (HEADER, b'wire\tGSM2\tGSM1'),
    (b'probe-A', b'probe-B'), (b'probe-A', b'foreign'), (b'probe-A', b'a' * 300),
    (b'probe-A', b'"probe-A'), (b'probe-A\t\t', b'probe-A\t'), (b'probe-A\t\t', b'probe-A\t\t\t'),
    (b'probe-A\t\t"%!"\n', b''), (b'!series_matrix_table_end', b'probe-C\tx\ty\n!series_matrix_table_end'),
    (b'"probe-B"', b'"probe-B"\n"probe-C"')])
def test_bad_structure_never_echoes_content(old, new):
    with pytest.raises(gate.Blocked) as err:
        parse(TEXT.replace(old, new))
    assert "SECRET" not in str(err.value)
    assert "foreign" not in str(err.value)


@pytest.mark.parametrize("mode", ["crc", "trailing", "truncated", "concatenated", "plain"])
def test_reject_bad_stream(mode):
    body = gzip.compress(TEXT)
    changed = {"crc": body[:-8] + bytes(8), "trailing": body + b"\x00", "truncated": body[:-3],
               "concatenated": body + body, "plain": TEXT}[mode]
    with pytest.raises(gate.Blocked):
        gate.scan(packet(changed), URL, SPEC, KEYS)


@pytest.mark.parametrize("name,value", [
    ("Content-Length", "0"), ("Content-Length", "1"), ("Content-Length", "123456789"),
    ("Content-Encoding", "gzip"), ("Content-Range", "bytes 0-9/30"), ("Location", URL),
    ("ETag", "duplicate"), ("Last-Modified", "duplicate"), ("Content-Length", None)])
def test_bad_transport(name, value):
    response = packet(gzip.compress(TEXT))
    if name == "Content-Length":
        del response.headers[name]
    if name == "ETag":
        response.headers.add_header(name, "A")
    if value is not None:
        response.headers.add_header(name, value)
    with pytest.raises(gate.Blocked):
        gate.scan(response, URL, SPEC, KEYS)


@pytest.mark.parametrize("attr, value", [("url", URL + "x"), ("status", 206)])
def test_changed_origin(attr, value):
    response = packet(gzip.compress(TEXT))
    setattr(response, attr, value)
    with pytest.raises(gate.Blocked):
        gate.scan(response, URL, SPEC, KEYS)
    assert response.tell() == 0


def test_drop_whole_gene_across_both_sites():
    maps = {"A": {"x": 1, "y": 1, "z": 2, "p": 3}, "B": {"u": 1, "v": 2, "w": 3}}
    observed = {"A": {"x", "z", "unused"}, "B": {"v", "w"}}
    keep, missing = gate.intersection({1, 2, 3}, maps, observed)
    assert keep == {2}
    assert missing == [(1, "A", "y"), (1, "B", "u"), (3, "A", "p")]


def test_catalog_mismatch():
    for observed in ({"A": {"x"}}, {"A": {"x"}, "B": {"p"}}):
        with pytest.raises(gate.Blocked):
            gate.intersection({1, 2}, {"A": {"x": 1, "y": 2}, "B": {"p": 1}}, observed)


def test_floor():
    labels = {i: str(i % 20 + 1) for i in range(10000)}
    assert gate.summary(set(labels), labels)["eligible"]
    assert not gate.summary(set(range(9999)), labels)["eligible"]
    assert not gate.summary(set(labels), dict.fromkeys(labels, "unplaced"))["eligible"]


def test_bad_pins(tmp_path):
    with pytest.raises(gate.Blocked):
        gate.verify(tmp_path, "0" * 64, "fake")


def test_verify_every_manifest_member(tmp_path):
    payload = tmp_path / "source.txt"
    payload.write_bytes(b"fixture")
    manifest = tmp_path / "manifest"
    manifest.write_text(sha256(payload.read_bytes()).hexdigest() + "  source.txt\n")
    pin = sha256(manifest.read_bytes()).hexdigest()
    gate.verify_manifest(manifest, pin)
    payload.write_bytes(b"changed")
    with pytest.raises(gate.Blocked):
        gate.verify_manifest(manifest, pin)


def test_no_redirect_or_fallback():
    with pytest.raises(gate.Blocked):
        gate.NoRedirect().redirect_request(None)


def test_recover_map_without_supplying_outcomes(tmp_path):
    samples = ["GSM2", "GSM1"]
    fake = dict(series="GSE9", ids=list(reversed(samples)), included=[dict(gsm="GSM1", rows_declared=2)],
                total_platform_ids=3)
    recording = parse(TEXT)
    evidence = gate.save_site(tmp_path, "A", recording, fake, "lock")
    assert evidence["selected_columns"] == {"GSM1": 2}
    assert evidence["matrix_keys"] == 2 and evidence["absent_platform_keys"] == 1
    assert (tmp_path / "A.ids").read_text().splitlines() == ['"probe-B"', "probe-A"]
    assert evidence["header"] == HEADER.decode()
    assert "SECRET" not in repr(evidence)
    assert gate.recover(tmp_path, "A", evidence, "lock") == {"probe-B", "probe-A"}
    with pytest.raises(gate.Blocked):
        gate.recover(tmp_path, "A", evidence, "other")
    (tmp_path / "A.ids").write_bytes(b"changed")
    with pytest.raises(gate.Blocked):
        gate.recover(tmp_path, "A", evidence, "lock")


def test_no_incomplete_or_duplicate_assignment():
    rows = [{"probe": "x", "atlas_index": 1, "common": "1", "standard": "1"},
            {"probe": "y", "atlas_index": 1, "common": "1", "standard": "1"},
            {"probe": "z", "atlas_index": 2, "common": "1", "standard": "1"},
            {"probe": "w", "atlas_index": 3, "common": "0", "standard": "1"}]
    assert gate.designated(rows) == {"x": 1, "y": 1, "z": 2}
    with pytest.raises(gate.Blocked):
        gate.designated(rows + [rows[1]])


def test_no_opaque_token_storage_before_or_after_header():
    reader = gate.Boundary(SPEC, KEYS)
    prefix = TEXT.split(b'"probe-B"')[0]
    reader.feed(prefix + b'"probe-B"\t' + b"\xff\x00SECRET" * 100)
    assert reader.discard and not reader.token and reader.tokens == [b'"probe-B"']
    assert "SECRET" not in repr(vars(reader))


def test_joint_receipt_restricts_both_maps(monkeypatch, tmp_path):
    earlier = tmp_path / "earlier"
    folder = tmp_path / "issued"
    folder.mkdir()
    (earlier / "issued").mkdir(parents=True)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "EARLIER", earlier)
    (earlier / "issued/common.tsv").write_text(
        "atlas_index\tgene\tchromosome\talso_standard\n1\tONE\t1\t1\n2\tTWO\tY\t0\n")
    spec = dict(SPEC, included=[dict(gsm="GSM2")], total_platform_ids=3)
    pins = []
    for site in gate.URLS:
        matrix = TEXT if site == "Cleveland" else TEXT.replace(b"probe-B", b"probe-C")
        report = gate.save_site(folder, site, parse(matrix), spec, "lock")
        receipt = folder / (site + ".json")
        receipt.write_text(json.dumps(report))
        pins.append(gate.digest(receipt))
        (earlier / f"issued/{site}.tsv").write_text(
            "probe\tatlas_index\tcommon\tstandard\nprobe-A\t1\t1\t1\nprobe-B\t2\t1\t0\n")
    with pytest.raises(gate.Blocked):
        gate.align("lock", pins[::-1])
    summary = gate.align("lock", pins)
    assert summary["axis"] == {"genes": 1, "chromosomes": ["1"], "eligible": False}
    assert summary["missing_by_site"] == {"Maryland": 1}
    assert not summary["measurements_authorized"]
    for site in gate.URLS:
        assert (folder / f"{site}.tsv").read_text().splitlines() == ["probe\tatlas_index", "probe-A\t1"]
    assert (folder / "missing.tsv").read_text().endswith("2\tMaryland\tprobe-B\n")
