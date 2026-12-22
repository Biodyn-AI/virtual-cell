"""Study 752. Only 751 metadata and artificial gzip bodies are used."""
from email.message import Message
import gzip
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from scripts import systems_serum_reader as reader


@pytest.fixture
def spec(monkeypatch):
    if (reader.BASE / reader.DESIGN).is_file():
        yield reader.specification()
        return
    # A clone without the USB can exercise parsing and lock checks with fake headers.
    inventory = {site:{} for site in reader.REPS}
    mapping = json.loads((reader.REPO / reader.MAPPING).read_text())
    for row in mapping["mapped"]:
        site = row["lab"]
        meta = inventory[site].setdefault(row["url"], {
            "header":[f"column{j}" for j in range(27 if site=="Trento" else 8)],
            "slots":{}, "size":5000000, "modified":"synthetic date",
        })
        if site == "Karolinska":
            meta["header"][5] = "Length"
        meta["header"][row["column"]] = row["label"]
        slot = (int(row["state"]=="higher"), int(row["fraction"]=="polysome"),
                reader.REPS[site].index(row["replicate"]))
        meta["slots"][slot] = row["column"]
    with tempfile.TemporaryDirectory() as work:
        base = Path(work).resolve()
        (base/reader.DESIGN).parent.mkdir()
        (base/reader.DESIGN).write_bytes(b"synthetic")
        monkeypatch.setattr(reader, "BASE", base)
        monkeypatch.setattr(reader, "DESIGN_PIN", reader.digest(b"synthetic"))
        monkeypatch.setattr(reader, "specification", lambda: inventory)
        yield inventory


def synthetic(site, inventory):
    """Build cells independently from accession offsets and raw table indices."""
    payloads = {}
    for url, meta in inventory.items():
        lines = ["# synthetic", "\t".join(f'"{name}"' for name in meta["header"])]
        for row in range(3):
            identity, name = f"g{3-row}.1", "" if row == 1 else "repeated"
            if site == "Trento":
                columns = [name, "chr1:1-3", identity] + ["ignored"] * 24
                for index in (9, 10, 13, 14, 21, 22, 25, 26):
                    columns[index] = str(index / 10 + row) if row else "0"
            else:
                sample = int(url.split("/")[-1][3:10])
                columns = [identity, "chr2;chr2", "1;3", "2;4", "+;+", "4", name,
                           str((sample-4107737) * row)]
            lines.append("\t".join(columns))
        payloads[url] = gzip.compress("\r\n".join(lines).encode(), mtime=0)
    return payloads


@pytest.mark.parametrize("site", ["Trento", "Karolinska"])
def test_all_assignments_and_identities(spec, site):
    tables = synthetic(site, spec[site])
    parsed = reader.parse_site(site, dict(reversed(tables.items())))
    assert set(parsed) == {"gene_id", "gene_name", "chromosome", "values"}
    for key in ("gene_id", "gene_name", "chromosome"):
        assert parsed[key].dtype.kind == "U"
    np.testing.assert_array_equal(parsed["gene_id"], ["g3.1", "g2.1", "g1.1"])
    np.testing.assert_array_equal(parsed["gene_name"], ["repeated", "", "repeated"])
    chromosome = "chr1:1-3" if site == "Trento" else "chr2;chr2"
    np.testing.assert_array_equal(parsed["chromosome"], [chromosome] * 3)
    y = parsed["values"]
    assert y.dtype == np.float64 and (y[0] == 0).all()
    if site == "Trento":
        expected = np.array([[[25,26],[13,14]], [[21,22],[9,10]]]) / 10
        np.testing.assert_array_equal(y[1:], [1+expected, 2+expected])
    else:
        expected = np.array([[2,3],[0,1]])[:, :, None] + np.arange(4)*10
        np.testing.assert_array_equal(y[1:], [expected, 2*expected])
    with pytest.raises(ValueError):
        reader.authenticate(site, tables)  # Much smaller than the published objects.


def rewrite(payloads, fn):
    key = next(reversed(payloads))
    lines = gzip.decompress(payloads[key]).decode().splitlines()
    payloads[key] = gzip.compress("\n".join(fn(lines)).encode(), mtime=0)


@pytest.mark.parametrize("value", ["", "-1", "-1e-500", "1e-500", "NaN", "inf", "1e1000", "1_0", "NA", "0x0"])
@pytest.mark.parametrize("site", ["Trento", "Karolinska"])
def test_bad_value(spec, site, value):
    tables = synthetic(site, spec[site])
    rewrite(tables, lambda lines: lines[:-1] + [lines[-1].rsplit("\t", 1)[0] + "\t" + value])
    with pytest.raises(ValueError):
        reader.parse_site(site, tables)


@pytest.mark.parametrize("value", ["0.25", "9007199254740993", "0.9999999999999999999999"])
def test_inexact_count(spec, value):
    tables = synthetic("Karolinska", spec["Karolinska"])
    rewrite(tables, lambda lines: lines[:-1] + [lines[-1].rsplit("\t", 1)[0] + "\t" + value])
    with pytest.raises(ValueError):
        reader.parse_site("Karolinska", tables)


@pytest.mark.parametrize("mutation", [
    lambda a: a[:2], lambda a: a[:-1], lambda a: a + a[-1:],
    lambda a: a[:2] + a[2:][::-1],
    lambda a: [line.replace("1;3", "2;4") for line in a],
    lambda a: [line.replace("repeated", "different") for line in a],
    lambda a: [line.replace("g2.1", "") for line in a],
    lambda a: [line.replace("g2.1", '"g2\t.1"') for line in a],
    lambda a: [line.replace("Length", "Other") for line in a],
    lambda a: a + ["broken"],
])
def test_annotation_and_header_drift(spec, mutation):
    tables = synthetic("Karolinska", spec["Karolinska"])
    rewrite(tables, mutation)
    with pytest.raises(ValueError):
        reader.parse_site("Karolinska", tables)


@pytest.mark.parametrize("action", ["missing", "extra", "swap", "truncated", "crc", "twice"])
def test_body_integrity(spec, action):
    tables = synthetic("Karolinska", spec["Karolinska"])
    first, second = list(tables)[:2]
    raw = tables[first]
    if action == "missing":
        del tables[first]
    elif action == "extra":
        tables["elsewhere"] = raw
    elif action == "swap":
        tables[first], tables[second] = tables[second], raw
    elif action == "truncated":
        tables[first] = raw[:-5]
    elif action == "crc":
        tables[first] = raw[:-8] + bytes(8)
    else:
        tables[first] = raw + raw
    with pytest.raises(ValueError):
        reader.parse_site("Karolinska", tables)


@pytest.fixture
def locked(monkeypatch, spec):
    # All temporary targets have artificial small sizes. Real 751 hashes remain checked.
    objects = {}
    for site, inventory in spec.items():
        objects.update(synthetic(site, inventory))
        for url, meta in inventory.items():
            meta["size"] = len(objects[url])
    monkeypatch.setattr(reader, "specification", lambda: spec)
    with tempfile.TemporaryDirectory() as work:
        repo = Path(work).resolve()
        for key in (reader.PLAN, reader.MAPPING, reader.SCRIPT):
            path = repo/key
            path.parent.mkdir(exist_ok=True)
            path.write_bytes((reader.REPO/key).read_bytes())
        protocol = "docs/test_plan.md"
        for key in (protocol, "scripts/train.py", "scripts/score.py"):
            (repo/key).write_text(key)
        monkeypatch.setattr(reader, "REPO", repo)
        files = {f.relative_to(repo).as_posix():reader.digest(f.read_bytes())
                 for f in repo.glob("*/*")}
        lock = {"sites":list(spec), "files":files, "protocol":files[protocol],
                "archives":{reader.DESIGN:reader.DESIGN_PIN}, "metadata":{"other":True}}
        yield repo/"lock.json", lock, objects


def pin_lock(path, lock):
    path.write_text(json.dumps(lock))
    return reader.digest(path.read_bytes())


def fake_response(spec, objects, url):
    meta = next(records[url] for records in spec.values() if url in records)
    stream = io.BytesIO(objects[url])
    stream.url, stream.status = url, 200
    stream.headers = Message()
    stream.headers["Content-Length"] = str(meta["size"])
    stream.headers["Last-Modified"] = meta["modified"]
    return stream


def test_rehearsal(spec, locked):
    path, lock, objects = locked
    calls = []

    def fixture(url):
        calls.append(url)
        return fake_response(spec, objects, url)

    payloads, manifest = reader.acquire(path, pin_lock(path, lock), fixture)
    assert len(calls) == len(set(calls)) == len(objects) == 17
    for site, tables in payloads.items():
        assert manifest["sites"][site] == reader.authenticate(site, tables)
        for url, raw in tables.items():
            record = manifest["sites"][site][url]
            assert record["sha256"] == reader.digest(objects[url])
            assert record["decoded_sha256"] == reader.digest(gzip.decompress(raw))


@pytest.mark.parametrize("fault", ["pin", "missing", "protocol", "inventory", "code", "path",
                                   "symlink", "duplicate", "sites", "relative"])
def test_block_before_callback(locked, fault):
    path, lock, _ = locked
    if fault == "missing":
        del lock["files"]["scripts/train.py"]
    elif fault == "protocol":
        lock["protocol"] = lock["files"][reader.PLAN]
    elif fault == "inventory":
        lock["archives"].clear()
    elif fault == "code":
        (path.parent/"scripts/score.py").write_text("changed")
    elif fault == "path":
        lock["files"]["docs/../scripts/train.py"] = lock["files"]["scripts/train.py"]
    elif fault == "symlink":
        (path.parent/"scripts/link.py").symlink_to("train.py")
        lock["files"]["scripts/link.py"] = lock["files"]["scripts/train.py"]
    elif fault == "sites":
        lock["sites"].reverse()
    elif fault == "relative":
        lock["files"]["./scripts/train.py"] = lock["files"]["scripts/train.py"]
    pin = pin_lock(path, lock)
    if fault == "duplicate":
        path.write_text('{"files":{},'+path.read_text()[1:])
        pin = reader.digest(path.read_bytes())
    with pytest.raises(ValueError):
        reader.acquire(path, "0"*64 if fault == "pin" else pin,
                       lambda _: pytest.fail("unlocked callback"))


@pytest.mark.parametrize("problem", ["status","redirect","Content-Length","Last-Modified",
                                     "Content-Range","Content-Encoding","Content-Disposition",
                                     "body","drift"])
def test_reject_unexpected_transport(spec, locked, problem):
    path, lock, objects = locked

    def broken(url):
        fake = fake_response(spec, objects, url)
        if problem == "status":
            fake.status = 206
        elif problem == "redirect":
            fake.url += "?unexpected"
        elif problem == "body":
            fake.truncate(10)
        elif problem == "drift":
            (path.parent/"scripts/train.py").write_text("changed")
        elif problem == "Content-Disposition":
            fake.headers[problem] = 'attachment; filename="other.gz"'
        else:
            del fake.headers[problem]
            fake.headers[problem] = "unexpected"
        return fake

    with pytest.raises(ValueError):
        reader.acquire(path, pin_lock(path, lock), broken)
