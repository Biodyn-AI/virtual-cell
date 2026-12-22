"""Manufactured HTTP/archive cases only; never fetch or interpret a data table."""
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("opaque_mcf_fixture", ROOT/"scripts/acquire_mcf10a_processed_sources_v1.py")
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def tgz(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, payload, kind in members:
            member = tarfile.TarInfo(name); member.type = kind
            member.mode = 0o777  # Archive permissions are recorded, never applied.
            if kind == tarfile.DIRTYPE: member.size = 0; archive.addfile(member)
            else: member.size = len(payload); archive.addfile(member, io.BytesIO(payload))
    return gzip.compress(stream.getvalue(), mtime=0)


def inspect(tmp_path, payload, **limits):
    path = tmp_path/"opaque.tgz"; path.write_bytes(payload)
    return worker.inspect_tgz(path, **limits)


def test_regular_directory_and_nested_container_are_only_hashed(tmp_path):
    nested = b"PK\x03\x04opaque manufactured nested ZIP bytes"
    payload = tgz([("./folder/", b"", tarfile.DIRTYPE), ("./folder/table.xlsx", nested, tarfile.REGTYPE)])
    report = inspect(tmp_path, payload)
    assert report["member_count"] == 2 and report["regular_files"] == 1
    row = report["members"][1]
    assert row["name"] == "folder/table.xlsx" and row["declared_name"] == "./folder/table.xlsx"
    assert row["bytes"] == len(nested) and row["sha256"] == hashlib.sha256(nested).hexdigest()
    assert row["archive_mode_octal"] == "0o777"
    assert {p.name for p in tmp_path.iterdir()} == {"opaque.tgz"}


@pytest.mark.parametrize("name", ["../escape", "folder/../escape", "/absolute", "C:/drive", "folder\\file", "a/"*9+"file"])
def test_unsafe_names_are_rejected_without_extraction(tmp_path, name):
    with pytest.raises(ValueError): inspect(tmp_path, tgz([(name, b"opaque", tarfile.REGTYPE)]))
    assert {p.name for p in tmp_path.iterdir()} == {"opaque.tgz"}


def test_normalized_name_collision_is_not_silently_renamed(tmp_path):
    with pytest.raises(ValueError):
        inspect(tmp_path, tgz([("a", b"one", tarfile.REGTYPE), ("./a", b"two", tarfile.REGTYPE)]))


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE,
    tarfile.FIFOTYPE, tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_SPARSE])
def test_links_special_files_and_extensions_reject(tmp_path, kind):
    with pytest.raises(ValueError): inspect(tmp_path, tgz([("untrusted", b"", kind)]))


@pytest.mark.parametrize("mutation", ["truncated_gzip", "bad_crc", "second_gzip", "trailing_bytes", "bad_tar_checksum", "nonzero_tar_trailer"])
def test_container_integrity_and_single_member_policy(tmp_path, mutation):
    payload = tgz([("a", b"opaque", tarfile.REGTYPE)])
    if mutation == "truncated_gzip": payload = payload[:-4]
    elif mutation == "bad_crc": payload = payload[:-8]+bytes([payload[-8]^1])+payload[-7:]
    elif mutation == "second_gzip": payload += gzip.compress(b"hidden", mtime=0)
    elif mutation == "trailing_bytes": payload += b"trailer"
    else:
        raw = bytearray(gzip.decompress(payload))
        if mutation == "bad_tar_checksum": raw[0] ^= 1
        else: raw[-1] = 1
        payload = gzip.compress(bytes(raw), mtime=0)
    with pytest.raises(ValueError): inspect(tmp_path, payload)


def test_member_record_and_expansion_budgets_fail_closed(tmp_path):
    payload = tgz([("a", b"123456", tarfile.REGTYPE), ("b", b"7", tarfile.REGTYPE)])
    for limits in ({"maximum_member_bytes":5}, {"maximum_records":1}, {"maximum_expanded":1024}):
        with pytest.raises(ValueError): inspect(tmp_path, payload, **limits)


def test_zero_remaining_expansion_rejects_before_inflation(tmp_path, monkeypatch):
    path = tmp_path/"opaque.tgz"; path.write_bytes(b"not opened")
    monkeypatch.setattr(worker.zlib, "decompressobj", lambda *a: pytest.fail("Inflation started with no allowance"))
    with pytest.raises(ValueError): list(worker._gzip_chunks(path, 0))


def test_exact_expansion_limit_and_multiple_output_chunks(tmp_path):
    payload = tgz([("a", b"opaque"*20000, tarfile.REGTYPE)])
    expected = len(gzip.decompress(payload))
    report = inspect(tmp_path, payload, maximum_expanded=expected)
    assert report["expanded_bytes"] == expected
    with pytest.raises(ValueError): inspect(tmp_path, payload, maximum_expanded=expected-1)


def test_root_directory_is_allowed_but_regular_root_and_nonzero_padding_reject(tmp_path):
    assert inspect(tmp_path, tgz([("./", b"", tarfile.DIRTYPE), ("a", b"x", tarfile.REGTYPE)]))["members"][0]["name"] == "."
    with pytest.raises(ValueError): inspect(tmp_path, tgz([("./", b"x", tarfile.REGTYPE)]))
    raw = bytearray(gzip.decompress(tgz([("a", b"x", tarfile.REGTYPE)]))); raw[513] = 1
    with pytest.raises(ValueError): inspect(tmp_path, gzip.compress(raw, mtime=0))


class FakeResponse:
    def __init__(self, body=b"abc", *, status=200, length="3", encoding="identity", url="https://official.test/a", error=None):
        self.body = body; self.code = status; self.headers = {"Content-Length":length,"Content-Encoding":encoding}
        self.url = url; self.error = error; self.reads = 0
    def geturl(self): return self.url
    def read(self, count):
        self.reads += 1
        if not self.body:
            if self.error is not None: raise self.error
            return b""
        chunk, self.body = self.body[:count], self.body[count:]
        return chunk


def test_read_limit_counts_sentinel_and_preserves_timeout_prefix():
    sink = io.BytesIO(); record = worker.read_response(FakeResponse(b"abcd", length="4"), sink, 4)
    assert sink.getvalue() == b"abcd" and record["body_complete"] is False and record["bytes"] == 4
    sink = io.BytesIO(); record = worker.read_response(FakeResponse(error=TimeoutError()), sink, 4)
    assert sink.getvalue() == b"abc" and record["body_complete"] is False and record["read_error"] == "TimeoutError"


@pytest.mark.parametrize("change", ["status", "length", "encoding", "redirect", "short", "excess"])
def test_strict_GET_contract_preserves_raw_candidate_then_rejects(tmp_path, change):
    kwargs = {}; body = b"abc"
    if change == "status": kwargs["status"] = 403
    elif change == "length": kwargs["length"] = "4"
    elif change == "encoding": kwargs["encoding"] = "gzip"
    elif change == "redirect": kwargs["url"] = "https://different.test/a"
    elif change == "short": body = b"ab"
    else: body = b"abcd"
    response = FakeResponse(body, **kwargs); path = tmp_path/"raw.tgz"
    report = worker.preserve_response(response, path, "https://official.test/a", 3)
    assert report["passed"] is False and path.read_bytes() == body[:4]
    with pytest.raises(FileExistsError): worker.preserve_response(response, path, "https://official.test/a", 3)


def test_successful_GET_requires_EOF_and_exact_length(tmp_path):
    path = tmp_path/"raw.tgz"; result = worker.preserve_response(FakeResponse(), path, "https://official.test/a", 3)
    assert result["passed"] is True and result["sha256"] == hashlib.sha256(b"abc").hexdigest()


def test_private_reserve_counts_raw_sentinel_inventory_rounding_and_directory(monkeypatch):
    monkeypatch.setattr(worker.os, "statvfs", lambda path: SimpleNamespace(f_frsize=4096))
    monkeypatch.setattr(worker, "private_inventory", lambda path: {"logical_bytes":4096,"allocated_bytes":4096})
    worker.reserve_archive_write(Path("unused"), 990407)
    monkeypatch.setattr(worker, "PRIVATE_CAP", 4096+((990408+4095)//4096)*4096+worker.INVENTORY_CAP)
    with pytest.raises(ValueError): worker.reserve_archive_write(Path("unused"), 990407)


def metadata_fixture():
    items = [{"path":name,"Name":name,"Size":size,"file_owner":"S-EPMC5989152","type":"file","isDirectory":"false"}
             for name,size in worker.ARTIFACTS]
    files = {"items":items,"pagination":{"offset":0,"limit":20,"total":3,"filtered":3}}
    info = {"httpLink":worker.STUDY_HTTP,"isPublic":True,"files":3,"relPath":"S-EPMC/152/S-EPMC5989152"}
    records = [{"method":"GET","requested_url":url,"status":200,"body_complete":True,"transport_passed":True}
               for url in worker.METADATA_URLS]
    records += [{"method":"HEAD","requested_url":worker.BASE+name,"status":None,"body_bytes_read":0,
                 "expected_bytes":size,"transport_passed":False,"request_error":"URLError: TLS handshake timeout"}
                for name,size in worker.ARTIFACTS]
    return files,info,{"records":records,"archive_GETs":0}


def test_official_metadata_pins_routes_sizes_but_never_promotes_failed_HEAD():
    files,info,record = metadata_fixture(); contract = worker.metadata_contract(files,info,record)
    assert [r["bytes"] for r in contract["archives"]] == [size for _,size in worker.ARTIFACTS]
    assert contract["HEAD_verified"] is False and contract["archive_GETs_before_frozen_stage"] == 0
    for mutation in ("size","route","private"):
        f,i,r = metadata_fixture()
        if mutation == "size": f["items"][0]["Size"] += 1
        elif mutation == "route": i["httpLink"] = "https://unapproved.test"
        else: i["isPublic"] = False
        with pytest.raises(ValueError): worker.metadata_contract(f,i,r)


def test_profile_is_lazy_and_requires_frozen_exact_approvals(monkeypatch):
    monkeypatch.setattr(worker,"contracts",lambda:pytest.fail("Actual metadata activated"))
    plan = {**worker.profile_contract(),"status":"DRAFT","metadata_contract_sha256":"a"*64,
        "input_sha256":dict.fromkeys(worker.INPUTS,"b"*64),"phase_files":list(worker.PHASE_FILES),"approval_sha256":{}}
    worker.require_plan(plan,frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan["status"]="FROZEN";plan["approval_sha256"]=dict.fromkeys(worker.APPROVALS,"c"*64)
    worker.require_plan(plan)
    plan["phase_files"].pop()
    with pytest.raises(ValueError): worker.require_plan(plan)


def test_absolute_stage_deadline_preserves_prefix_and_restores_alarm(monkeypatch):
    handlers = {worker.signal.SIGALRM: "original"}; timers = []
    monkeypatch.setattr(worker.time, "monotonic", lambda: 10.)
    monkeypatch.setattr(worker.signal, "getsignal", lambda signum: handlers[signum])
    monkeypatch.setattr(worker.signal, "getitimer", lambda which: (0., 0.))
    monkeypatch.setattr(worker.signal, "signal", lambda signum, handler: handlers.update({signum: handler}))
    monkeypatch.setattr(worker.signal, "setitimer", lambda which, delay, interval=0.: timers.append((delay, interval)))
    response = FakeResponse()
    def slow(count):
        if response.body:
            chunk, response.body = response.body, b""; return chunk
        handlers[worker.signal.SIGALRM](worker.signal.SIGALRM, None)
    response.read = slow; sink = io.BytesIO()
    with worker.transport_deadline(25.):
        record = worker.read_response(response, sink, 4)
    assert sink.getvalue() == b"abc" and record["read_error"] == "TimeoutError"
    assert timers == [(15., 0.), (0., 0.)] and handlers[worker.signal.SIGALRM] == "original"


def test_first_failed_GET_stops_and_keeps_prefix_and_bounded_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path); monkeypatch.setattr(worker, "PRIVATE", tmp_path/"private")
    (tmp_path/"results").mkdir()
    contract = {"archives": [{"name":name,"bytes":3,"url":worker.BASE+name} for name,_ in worker.ARTIFACTS]}
    plan = {**worker.profile_contract(), "status":"FROZEN", "input_sha256":{}, "phase_files":list(worker.PHASE_FILES),
        "metadata_contract_sha256":worker.contract_digest(contract), "approval_sha256":dict.fromkeys(worker.APPROVALS,"b"*64)}
    path = tmp_path/"plan.json"; path.write_bytes(worker.encoded(plan)); expected = worker.digest(path)
    for name in worker.APPROVALS: (tmp_path/name).write_text('{"passed":true}')
    monkeypatch.setattr(worker, "require_plan", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "authenticate", lambda *a: None); monkeypatch.setattr(worker,"verify_map",lambda *a:None)
    monkeypatch.setattr(worker, "resources", lambda *a, **kw: {})
    monkeypatch.setattr(worker, "contracts", lambda: contract)
    monkeypatch.setattr(worker.os, "sched_setaffinity", lambda *a:None, raising=False)
    monkeypatch.setattr(worker.resource, "setrlimit", lambda *a:None)
    calls=[]
    def opened(request, timeout):
        calls.append((request.full_url, timeout))
        response = FakeResponse(status=403, url=request.full_url); response.close=lambda:None
        return response
    monkeypatch.setattr(worker.urllib.request,"build_opener",lambda *a:SimpleNamespace(open=opened))
    assert worker.run(path,expected) == 1 and len(calls) == 1
    assert (worker.PRIVATE/worker.ARTIFACTS[0][0]).read_bytes() == b"abc"
    result=json.loads((tmp_path/worker.RESULT).read_text())
    assert result["passed"] is False and result["unattempted_archives"] == [n for n,_ in worker.ARTIFACTS[1:]]
    assert result["private_journal"]["files"][worker.ARTIFACTS[0][0]]["bytes"] == 3
