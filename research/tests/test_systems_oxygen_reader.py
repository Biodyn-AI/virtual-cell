"""Study 768. No quantitative GEO table is opened by these tests."""
from email.message import Message
import gzip
import io
import json
import shutil

import numpy as np
import pytest

from scripts import systems_oxygen_reader as reader


@pytest.fixture(scope="module")
def technical():
    if (reader.BASE / reader.DESIGN).is_file():
        return reader.specification()
    # An offline clone without the USB can still exercise parsing using the pinned map.
    packet = reader.receipt(reader.REPO / reader.MAPPING, reader.MAPPING_PIN)
    lab = {name:{} for name in reader.REPS}
    for record in packet["mapped"]:
        site = record["lab"]
        width = 17 if site == "Barcelona" else 31
        meta = lab[site].setdefault(record["url"], {
            "header":[f"column{j}" for j in range(width)], "slots":{},
            "size":5000000, "modified":"synthetic"})
        meta["header"][record["column"]] = record["label"]
        slot = (int(record["state"]=="higher"), int(record["fraction"]=="polysome"),
                reader.REPS[site].index(record["replicate"]))
        meta["slots"][slot] = record["column"]
    return lab


@pytest.fixture
def spec(monkeypatch, technical):
    # Reuse the checked headers without repeated USB reads in numeric tests.
    snapshot = {name:{url:dict(meta) for url,meta in payload.items()}
                for name,payload in technical.items()}
    monkeypatch.setattr(reader, "specification", lambda: snapshot)
    return snapshot


def fixture(spec, site, *, bad=None, labels=None):
    """Populate only the designated columns. Compute them without using the slot map."""
    [(url,meta)] = spec[site].items()
    if labels is None:
        labels = (["ENSG00000000002.17,AB,protein_coding", "ENSG00000000001.2,AB,",
                   "6877", "DEF,,coding"] if site == "Barcelona"
                  else ["0007124", "A-B", "ENSG00000000001.2", "2"])
    included = [1,2,5,6,9,10,13,14] if site == "Barcelona" else range(15,31)
    lines = ["\t".join(meta["header"])]
    for i,raw_label in enumerate(labels):
        fields = [f'"{raw_label}"'] + ["do not parse"]*(len(meta["header"])-1)
        for k in included:
            fields[k] = str(i*k / (10 if site=="Barcelona" else 1))
        if bad is not None:
            fields[included[-1]] = bad
        lines.append("\t".join(fields))
    return {url:gzip.compress("\r\n".join(lines).encode(),mtime=0)}


@pytest.mark.parametrize("site", ["Barcelona","Karolinska"])
def test_mapping_order_and_labels(spec, site):
    inputs = fixture(spec,site)
    parsed = reader.parse_site(site, inputs)
    assert set(parsed) == {"raw_label","gene_id","gene_name","gene_type","values"}
    for k in ("raw_label","gene_id","gene_name","gene_type"):
        assert parsed[k].dtype.kind == "U" and parsed[k].shape == (4,)
    if site == "Barcelona":
        assert parsed["gene_id"].tolist() == ["ENSG00000000002.17","ENSG00000000001.2","6877","DEF"]
        assert parsed["gene_name"].tolist() == ["AB","AB","",""]
        assert parsed["gene_type"].tolist() == ["protein_coding","","","coding"]
        assert parsed["raw_label"][1] == "ENSG00000000001.2,AB,"
        cols = np.array([[[1,9],[5,13]], [[2,10],[6,14]]])
    else:
        assert parsed["gene_id"].tolist() == ["0007124","A-B","ENSG00000000001.2","2"]
        np.testing.assert_array_equal(parsed["gene_id"], parsed["raw_label"])
        assert (parsed["gene_name"] == "").all() and (parsed["gene_type"] == "").all()
        cols = np.array([[27,23],[19,15]])[:,:,None]+np.arange(4)
    assert parsed["values"].dtype == np.float64
    expected = np.arange(4)[:,None,None,None]*cols
    np.testing.assert_array_equal(parsed["values"],expected/(10 if site=="Barcelona" else 1))
    with pytest.raises(ValueError):
        reader.authenticate(site,inputs)


@pytest.mark.parametrize("site", ["Barcelona","Karolinska"])
@pytest.mark.parametrize("value", ["", "-1", "inf", "NaN", "1e450", "0x0", "1_0", "1e-500", " 2", "\x00"])
def test_invalid_numbers(spec, site, value):
    with pytest.raises(ValueError):
        reader.parse_site(site, fixture(spec, site, bad=value))


@pytest.mark.parametrize("value", ["1.5","9007199254740992","1.0000000000000000000001"])
def test_inexact_integer(spec,value):
    with pytest.raises(ValueError):
        reader.parse_site("Karolinska", fixture(spec,"Karolinska",bad=value))


@pytest.mark.parametrize("labels", [[],[""],["a","a"],["a,b"],["a,b,c,d"],[",x,y"],[" a"],["a\tb"]])
def test_bad_identity(spec, labels):
    with pytest.raises(ValueError):
        reader.parse_site("Barcelona", fixture(spec,"Barcelona",labels=labels))


def test_no_gene_mapping(spec):
    labels = ["abc.1,D,protein", "abc.1,D,pseudo"]
    packet = reader.parse_site("Barcelona", fixture(spec,"Barcelona",labels=labels))
    assert packet["raw_label"].tolist() == labels
    assert packet["gene_id"].tolist() == ["abc.1","abc.1"]


@pytest.mark.parametrize("change", ["missing","extra","swap","truncated","corrupt","trailing",
                                    "multiple","header","order","comments","encoding","width"])
def test_bad_object(spec,change):
    [(url,raw)] = fixture(spec,"Barcelona").items()
    objects = {url:raw}
    if change == "missing":
        objects.clear()
    elif change == "extra":
        objects["https://example.com/unknown"] = raw
    elif change == "swap":
        objects[url] = next(iter(fixture(spec,"Karolinska").values()))
    elif change in ("truncated","corrupt","trailing","multiple"):
        objects[url] = {"truncated":raw[:-3], "corrupt":raw[:-8]+bytes(8),
                        "trailing":raw+b"x","multiple":raw+raw}[change]
    else:
        table = gzip.decompress(raw)
        labels, rest = table.split(b"\r\n",1)
        objects[url] = gzip.compress({
            "header":b"wrong"+table, "order":b"\t".join(reversed(labels.split(b"\t")))+b"\n"+rest,
            "comments":b"# hidden\n"+table, "encoding":table+b"\xff", "width":table+b"\t1"
        }[change])
    with pytest.raises(ValueError):
        reader.parse_site("Barcelona",objects)


@pytest.fixture
def locked(spec,tmp_path,monkeypatch):
    objects = {}
    for site, inventory in spec.items():
        objects.update(fixture(spec,site))
        for url,meta in inventory.items():
            meta["size"] = len(objects[url])
    repo = tmp_path.resolve()
    for key in (reader.PLAN,reader.SCRIPT,reader.MAPPING,reader.SHARED):
        (repo/key).parent.mkdir(exist_ok=True)
        shutil.copyfile(reader.REPO/key,repo/key)
    for key in ("docs/confirm_plan.md","scripts/train.py","scripts/score.py"):
        (repo/key).write_text(key)
    files = {path.relative_to(repo).as_posix():reader.digest(path.read_bytes())
             for path in repo.glob("*/*")}
    monkeypatch.setattr(reader,"REPO",repo)
    if not (reader.BASE/reader.DESIGN).is_file():
        (repo/reader.DESIGN).parent.mkdir(parents=True)
        (repo/reader.DESIGN).write_bytes(b"fixture")
        monkeypatch.setattr(reader,"BASE",repo)
        monkeypatch.setattr(reader,"DESIGN_PIN",reader.digest(b"fixture"))
    lock = dict(sites=list(reader.REPS),files=files,archives={reader.DESIGN:reader.DESIGN_PIN},
                protocol=files["docs/confirm_plan.md"])
    return repo/"lock.json",lock,objects


@pytest.mark.parametrize("fault", ["pin","protocol","shared","script","training","archives","duplicate",
                                   "traversal","symlink","sites"])
def test_preflight_before_callback(locked,fault):
    path,lock,_ = locked
    files = lock["files"]
    if fault == "protocol":
        lock["protocol"] = reader.PLAN_PIN
    elif fault == "shared":
        del files[reader.SHARED]
    elif fault == "script":
        (path.parent/reader.SCRIPT).write_text("different")
    elif fault == "training":
        del files["scripts/train.py"]
    elif fault == "archives":
        lock["archives"].clear()
    elif fault == "sites":
        lock["sites"].reverse()
    elif fault == "traversal":
        files["scripts/../scripts/train.py"] = files["scripts/train.py"]
    elif fault == "symlink":
        (path.parent/"scripts/link.py").symlink_to("train.py")
        files["scripts/link.py"] = files["scripts/train.py"]
    raw = json.dumps(lock)
    path.write_text('{"files":{},'+raw[1:] if fault=="duplicate" else raw)
    pin = reader.digest(path.read_bytes()) if fault!="pin" else "0"*64
    with pytest.raises(ValueError):
        reader.acquire(path,pin,lambda _:pytest.fail("unlocked callback"))


@pytest.mark.parametrize("fault", [None,"status","url","Content-Range","Content-Encoding","Content-Length",
                                   "Last-Modified","Content-Disposition","Location","duplicate","truncated","drift"])
def test_acquisition_contract(spec,locked,fault):
    path, lock, objects = locked
    path.write_text(json.dumps(lock))
    pin = reader.digest(path.read_bytes())
    calls = []

    def fake(url):
        calls.append(url)
        meta = next(v[url] for v in spec.values() if url in v)
        response = io.BytesIO(objects[url])
        response.status = 206 if fault=="status" else 200
        response.url = url+"?" if fault=="url" else url
        headers = response.headers = Message()
        headers["Content-Length"] = str(meta["size"])
        headers["Last-Modified"] = meta["modified"]
        if fault == "truncated":
            response.truncate(10)
        elif fault == "drift":
            (path.parent/"scripts/train.py").write_text("changed")
        elif fault == "duplicate":
            headers["Content-Length"] = str(meta["size"])
        elif fault == "Content-Disposition":
            headers[fault] = 'attachment; filename="elsewhere"'
        elif fault and fault[0].isupper():
            del headers[fault]
            headers[fault] = "unexpected"
        return response

    if fault:
        with pytest.raises(ValueError):
            reader.acquire(path,pin,fake)
        return
    payloads,manifest = reader.acquire(path,pin,fake)
    assert len(set(calls)) == len(calls) == 2
    for site,inputs in payloads.items():
        [(url,body)] = inputs.items()
        assert manifest["sites"][site][url]["sha256"] == reader.digest(objects[url])
        assert manifest["sites"][site][url]["decoded_sha256"] == reader.digest(gzip.decompress(body))
