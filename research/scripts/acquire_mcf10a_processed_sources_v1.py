"""Frozen, opaque three-archive acquisition; no extraction or table reader."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shutil
import signal
import stat
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
PHASE = "mcf10a_processed_source_access_v1"
PRIVATE = Path("/home/ubuntu/.cache/vhcell-mcf10a-processed-sources-v1")
PRIVATE_CAP = 2097152
INVENTORY_CAP = 131072
RESULT = "results/mcf10a_processed_source_access_v1.json"
RESULT_CAP = 16384
POLICY = "results/resource_budget_phase_v55.json"
METADATA = "results/mcf10a_processed_source_metadata_v1.json"
FILES_RESPONSE = "artifacts/mcf10a_processed_source_access_v1/biostudies_files_response.bin"
INFO_RESPONSE = "artifacts/mcf10a_processed_source_access_v1/biostudies_info_response.bin"
STUDY_HTTP = "https://ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/152/S-EPMC5989152"
BASE = STUDY_HTTP + "/Files/"
METADATA_URLS = (
    "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC5989152/files?offset=0&limit=20",
    "https://www.ebi.ac.uk/biostudies/api/v1/studies/S-EPMC5989152/info")
ARTIFACTS = (("wellcomeopenres-3-15665-s0005.tgz", 304564),
             ("wellcomeopenres-3-15665-s0006.tgz", 990407),
             ("wellcomeopenres-3-15665-s0000.tgz", 100400))
MAX_EXPANDED = 33554432
MAX_MEMBER = 16777216
MAX_RECORDS = 128
APPROVALS = ("results/mcf10a_processed_source_access_root_review_v1.json",
             "results/mcf10a_processed_source_access_prelaunch_review_v1.json")
ROOT_PRODUCER = "code_history/review_mcf10a_processed_sources_root_v1.py"
SAVED_PRODUCER = "code_history/review_mcf10a_processed_sources_saved_v1.py"
AUTHOR_FILES = ("scripts/acquire_mcf10a_processed_sources_v1.py", "tests/test_mcf10a_processed_sources_v1.py",
                "docs/MCF10A_PROCESSED_SOURCE_ACCESS_V1_PLAN.md")
FIXED_PINS = {
    POLICY: "4e4e3cadfaed7ef6e1173b7fb323a69d1a608d88dd6551ad7be583262305c8f6",
    METADATA: "fbff4007c440455a330cf459e727b38b0435942eb0c7c02706e2659f62169987",
    FILES_RESPONSE: "aea54be48f60719b817cd6b08161af1a8d49c70035734d42d910f2a139a86584",
    INFO_RESPONSE: "a3e6775fc579247b85c60bbd26cb7a01c1182ca2067fea958bf9da5c7e61506b",
    "docs/MCF10A_ABUNDANCE_TURNOVER_CANDIDATES.md": "8cf5d805955c6d92ee38573d926b15f7b11cf314322c1b0d6871ec7bacca98d3",
    "docs/MCF10A_TRANSCRIPT_REFERENCE_GATE.md": "21c6f43971d347758f124355d3adfbd51a4fd875c9d73151694e141c6e9c1693"}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
PHASE_FILES = (*AUTHOR_FILES, FILES_RESPONSE, INFO_RESPONSE, METADATA, ROOT_PRODUCER,
    "models/mcf10a_processed_source_access_draft_v1.json", "models/mcf10a_processed_source_access_v1.json",
    *APPROVALS, SAVED_PRODUCER, "results/mcf10a_processed_source_access_saved_review_v1.json", RESULT,
    "docs/MCF10A_PROCESSED_SOURCE_ACCESS_V1_RESULT.md", "results/mcf10a_processed_source_access_preservation_v1.json")
LIMITS = {"CPU_seconds": 60, "whole_wall_seconds": 75, "HTTP_stage_timeout_seconds": 15,
    "HTTP_total_wall_seconds": 60, "RSS_bytes": 536870912, "prelaunch_MemAvailable_bytes": 7516192768,
    "live_MemAvailable_bytes": 6442450944, "CPU_affinity": [0], "core_limit": 0}


def read(path): return json.loads(Path(path).read_text())
def encoded(value): return (json.dumps(value, separators=(",", ":"), allow_nan=False)+"\n").encode()
def contract_digest(value): return hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()).hexdigest()


def need(condition, message):
    if not condition: raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""): result.update(chunk)
    return result.hexdigest()


def profile_contract():
    return {"schema": PHASE, "maximum_code_bytes": 196608, "result_path": RESULT, "maximum_result_bytes": RESULT_CAP,
        "limits": dict(LIMITS), "private_journal": {"path": str(PRIVATE), "maximum_bytes": PRIVATE_CAP},
        "private_inventory_maximum_bytes": INVENTORY_CAP, "archives": [{"name": n, "bytes": s, "url": BASE+n} for n,s in ARTIFACTS],
        "maximum_HTTP_body_bytes_including_sentinels": 1395374, "HEAD_verified": False,
        "GET_requirements": "One HTTP200 identity GET each, no redirect/retry/resume/fallback; exact Content-Length and EOF/byte count; stop at first failure.",
        "opaque_limits": {"expanded_tar_bytes_total": MAX_EXPANDED, "member_bytes": MAX_MEMBER, "tar_records_total": MAX_RECORDS,
            "member_name_bytes": 256, "path_depth": 8, "gzip_members_per_archive": 1},
        "scope": "Opaque gzipCRC/tar-safe inventory only. No extraction, recursive container, schema, ID, license-body or quantitative interpretation."}


def require_plan(plan, frozen=True):
    need(not any(plan.get(k) != v for k,v in profile_contract().items()) and plan.get("status") in ("DRAFT", "FROZEN")
         and set(plan.get("input_sha256", {})) == set(INPUTS) and plan.get("phase_files") == list(PHASE_FILES)
         and re.fullmatch("[0-9a-f]{64}", str(plan.get("metadata_contract_sha256", ""))), "Exact lazy opaque profile/input/16-file contract required")
    if frozen: need(plan["status"] == "FROZEN" and set(plan.get("approval_sha256", {})) == set(APPROVALS), "Frozen root/peer approvals required")


def verify_map(pins):
    for name, checksum in pins.items():
        path = ROOT/name
        need(not Path(name).is_absolute() and ".." not in Path(name).parts and path.is_file() and not path.is_symlink()
             and path.resolve().is_relative_to(ROOT) and digest(path) == checksum, "Pinned project evidence changed: "+name)


def authenticate(plan):
    need(all(plan["input_sha256"].get(n) == h for n,h in FIXED_PINS.items()), "Fixed metadata/policy/source provenance required")
    verify_map(plan["input_sha256"])


def verify_approvals(plan):
    for name, checksum in plan["approval_sha256"].items():
        verify_map({name: checksum}); need(read(ROOT/name).get("passed") is True, "Passed frozen approval required")


def metadata_contract(files, info, evidence):
    items = files.get("items", []); pagination = files.get("pagination", {})
    need(info.get("isPublic") is True and info.get("httpLink") == STUDY_HTTP and info.get("relPath") == "S-EPMC/152/S-EPMC5989152",
         "Official public BioStudies route required")
    need(pagination.get("offset") == 0 and pagination.get("limit") == 20 and pagination.get("total") == len(items) == info.get("files")
         and len(items) <= 20 and len({r["path"] for r in items}) == len(items), "Complete bounded official file listing required")
    by_name = {r["path"]: r for r in items}
    archives = []
    for name, size in ARTIFACTS:
        row = by_name.get(name, {})
        need(row.get("Name") == name and type(row.get("Size")) is int and row["Size"] == size
             and row.get("file_owner") == "S-EPMC5989152" and row.get("type") == "file" and row.get("isDirectory") == "false",
             "Exact selected official archive identity/size required")
        archives.append({"name": name, "bytes": size, "url": BASE+name})
    records = evidence["records"]
    need(len(records) == 5 and evidence["archive_GETs"] == 0, "Only the two metadata GETs and three prior HEADs allowed")
    for record, url in zip(records[:2], METADATA_URLS):
        need(record.get("method") == "GET" and record.get("requested_url") == url and record.get("status") == 200
             and record.get("body_complete") is True and record.get("transport_passed") is True, "Successful official metadata response required")
    for record, (name, size) in zip(records[2:], ARTIFACTS):
        need(record.get("method") == "HEAD" and record.get("requested_url") == BASE+name and record.get("expected_bytes") == size
             and record.get("status") is None and record.get("transport_passed") is False and record.get("body_bytes_read") == 0
             and isinstance(record.get("request_error"), str), "Preserved unverified HEAD transport evidence required")
    return {"schema": "mcf10a_processed_source_contract_v1", "study": "S-EPMC5989152", "archives": archives,
        "metadata_receipt_sha256": FIXED_PINS[METADATA], "metadata_response_sha256": [FIXED_PINS[FILES_RESPONSE], FIXED_PINS[INFO_RESPONSE]],
        "HEAD_verified": False, "HEAD_scope": "All three TLS handshake attempts failed; official API routes/sizes, not HEAD success, bind the future GETs.",
        "archive_GETs_before_frozen_stage": 0, "supplement_license_body_read": False,
        "context": "Engineered MCF10A Src-ER study; baseline copies and basal ExpB turnover. No same-culture signaling or physical stock join asserted."}


def contracts():
    verify_map(FIXED_PINS)
    evidence = read(ROOT/METADATA)
    for record, name in zip(evidence["records"][:2], (FILES_RESPONSE, INFO_RESPONSE)):
        need(record["body_sha256"] == FIXED_PINS[name] and record["body_bytes"] == (ROOT/name).stat().st_size, "Exact metadata response body evidence")
    return metadata_contract(read(ROOT/FILES_RESPONSE), read(ROOT/INFO_RESPONSE), evidence)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None


@contextmanager
def transport_deadline(absolute_time):
    """One POSIX alarm spans TLS open and all reads, not each socket read."""
    remaining = absolute_time-time.monotonic()
    need(math.isfinite(remaining) and remaining > 0, "Absolute archive stage deadline exhausted")
    need(signal.getitimer(signal.ITIMER_REAL) == (0., 0.), "Existing real-time alarm cannot be displaced")
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame): raise TimeoutError("Absolute archive transport deadline")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, previous)


def read_response(response, sink, limit):
    """Stream every returned prefix before assessing EOF, errors or the cap."""
    count = 0; read_chunk = getattr(response, "read1", response.read)
    try:
        while count < limit:
            chunk = read_chunk(min(8192, limit-count))
            if not chunk: return {"bytes": count, "body_complete": True, "read_error": None}
            need(len(chunk) <= limit-count, "Reader exceeded its registered cap")
            sink.write(chunk); sink.flush(); count += len(chunk)
        return {"bytes": count, "body_complete": False, "read_error": "BodyLimitIncludingSentinel"}
    except Exception as error:
        partial = getattr(error, "partial", b"")[:limit-count]
        if partial: sink.write(partial); sink.flush(); count += len(partial)
        return {"bytes": count, "body_complete": False, "read_error": type(error).__name__}


def preserve_response(response, path, url, expected):
    headers = {k: str(response.headers.get(k))[:512] for k in
        ("Content-Length", "Content-Encoding", "Content-Type", "ETag", "Last-Modified", "Location") if response.headers.get(k) is not None}
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "wb") as sink:
        record = read_response(response, sink, expected+1); sink.flush(); os.fsync(sink.fileno())
    get_all = getattr(response.headers, "get_all", None)
    lengths = get_all("Content-Length", []) if get_all else [response.headers.get("Content-Length")]
    passed = (response.code == 200 and response.geturl() == url and lengths == [str(expected)]
        and response.headers.get("Content-Encoding", "identity").lower() in ("", "identity")
        and record["body_complete"] and record["bytes"] == expected)
    return {"passed": bool(passed), "method": "GET", "attempts": 1, "requested_url": url, "actual_url": response.geturl(), "status": response.code,
        "headers": headers, "expected_bytes": expected, **record, "sha256": digest(path)}


def _gzip_chunks(path, maximum):
    need(type(maximum) is int and maximum > 0, "Positive remaining expansion budget required")
    decoder = zlib.decompressobj(31); total = 0
    try:
        with Path(path).open("rb") as stream:
            for compressed in iter(lambda: stream.read(65536), b""):
                need(not decoder.eof, "Trailing bytes or a second gzip member forbidden")
                pending = compressed
                while pending:
                    output = decoder.decompress(pending, min(65536, maximum-total))
                    total += len(output)
                    need(total <= maximum and not (total == maximum and not decoder.eof), "Expanded tar byte budget exhausted")
                    if output: yield output
                    need(not decoder.unused_data, "Trailing bytes or a second gzip member forbidden")
                    pending = decoder.unconsumed_tail
            need(decoder.eof, "Truncated gzip/CRC trailer")
    except zlib.error as error:
        raise ValueError("Invalid gzip header, CRC or length trailer") from error


class _ExpandedReader:
    def __init__(self, chunks): self.chunks = iter(chunks); self.buffer = b""; self.total = 0
    def read(self, count):
        while len(self.buffer) < count:
            try: self.buffer += next(self.chunks)
            except StopIteration: break
        value, self.buffer = self.buffer[:count], self.buffer[count:]; self.total += len(value)
        return value
    def exact(self, count):
        value = self.read(count); need(len(value) == count, "Truncated tar record or member")
        return value


def _member_name(name, directory):
    need(isinstance(name, str) and len(name.encode("utf-8")) <= 256 and "\\" not in name
         and not name.startswith("/") and not re.match("^[A-Za-z]:", name) and not any(ord(c) < 32 for c in name), "Unsafe archive path")
    parts = PurePosixPath(name).parts
    need(".." not in parts and len(parts) <= 8, "Unsafe archive traversal/depth")
    normalized = str(PurePosixPath(name))
    need(normalized not in ("", ".") or directory, "Regular member needs a nonempty relative path")
    return normalized


def inspect_tgz(path, *, maximum_expanded=MAX_EXPANDED, maximum_member_bytes=MAX_MEMBER, maximum_records=MAX_RECORDS):
    """Hash opaque regular members; never extract or recursively open them."""
    need(type(maximum_records) is int and maximum_records > 0 and type(maximum_member_bytes) is int and maximum_member_bytes > 0,
         "Positive remaining record/member budgets required")
    reader = _ExpandedReader(_gzip_chunks(path, maximum_expanded)); members = []; names = set(); regular = 0
    while True:
        block = reader.exact(512)
        if block == bytes(512):
            need(reader.exact(512) == bytes(512), "Two zero tar end blocks required")
            while True:
                tail = reader.read(65536)
                if not tail: break
                need(not any(tail), "Nonzero trailing tar payload forbidden")
            break
        need(len(members) < maximum_records, "Tar record budget exhausted")
        try: info = tarfile.TarInfo.frombuf(block, encoding="utf-8", errors="strict")
        except (tarfile.HeaderError, UnicodeError, ValueError) as error: raise ValueError("Invalid tar header/checksum") from error
        need(info.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE), "Links, special files and extension/sparse records forbidden")
        directory = info.type == tarfile.DIRTYPE; name = _member_name(info.name, directory)
        need(name not in names, "Duplicate normalized archive member")
        names.add(name)
        need(0 <= info.size <= maximum_member_bytes and (not directory or info.size == 0), "Member size/domain limit")
        checksum = hashlib.sha256(); remaining = info.size
        while remaining:
            chunk = reader.exact(min(65536, remaining)); checksum.update(chunk); remaining -= len(chunk)
        padding = (-info.size) % 512
        if padding: need(not any(reader.exact(padding)), "Nonzero member padding forbidden")
        if not directory: regular += 1
        members.append({"name": name, "declared_name": info.name, "kind": "directory" if directory else "file",
            "bytes": info.size, "sha256": None if directory else checksum.hexdigest(), "archive_mode_octal": oct(info.mode)})
    need(regular > 0, "At least one opaque regular archive member required")
    return {"expanded_bytes": reader.total, "member_count": len(members), "regular_files": regular, "members": members}


def private_inventory(prefix):
    prefix = Path(prefix)
    if not prefix.exists(): return {"files": {}, "logical_bytes": 0, "allocated_bytes": 0}
    st = prefix.lstat(); need(not prefix.is_symlink() and prefix.resolve() == prefix and stat.S_ISDIR(st.st_mode)
        and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700, "Canonical owned0700 private directory required")
    files = {}; logical, allocated = st.st_size, st.st_blocks*512
    for path in prefix.iterdir():
        s = path.lstat(); need(path.name in {*(n for n,_ in ARTIFACTS), "inventory.json"} and stat.S_ISREG(s.st_mode)
            and not path.is_symlink() and s.st_uid == os.getuid() and s.st_nlink == 1 and stat.S_IMODE(s.st_mode) == 0o600, "Exclusive regular0600 private artifact required")
        files[path.name] = {"bytes": s.st_size, "allocated_bytes": s.st_blocks*512, "sha256": digest(path)}
        logical += s.st_size; allocated += s.st_blocks*512
    need(max(logical, allocated) <= PRIVATE_CAP, "Private2MiB logical/allocated cap")
    return {"files": files, "logical_bytes": logical, "allocated_bytes": allocated}


def reserve_archive_write(prefix, expected):
    """Reserve the entire next raw prefix, inventory and directory growth first."""
    block = os.statvfs(prefix).f_frsize; used = private_inventory(prefix)
    rounded = lambda size: ((size+block-1)//block)*block
    need(block > 0 and max(used["logical_bytes"], used["allocated_bytes"])
         +rounded(expected+1)+rounded(INVENTORY_CAP)+block <= PRIVATE_CAP,
         "Raw sentinel/private inventory allocation reserve")


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT/POLICY); code = sum((ROOT/n).stat().st_size for n in plan["phase_files"] if (ROOT/n).is_file())+extra
    project = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())+extra; free = shutil.disk_usage(ROOT).free-extra
    future = policy["open_phases"][PHASE]["maximum_complete_project_bytes"]-code+sum(v["remaining_bytes"] for n,v in policy["open_phases"].items() if n != PHASE)+policy["reserved_future_output_bytes"]
    used = private_inventory(PRIVATE); remaining_private = PRIVATE_CAP-max(used["logical_bytes"], used["allocated_bytes"])
    other_private = sum(v for n,v in policy.get("new_private_caches", {}).items() if n != PHASE)
    memory = next(int(v.split()[1])*1024 for v in Path("/proc/meminfo").read_text().splitlines() if v.startswith("MemAvailable:"))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(code <= plan["maximum_code_bytes"] and project+future < policy["maximum_project_path_visible_bytes"]
        and free-future-remaining_private-other_private >= policy["minimum_filesystem_free_bytes"]
        and memory >= LIMITS["prelaunch_MemAvailable_bytes" if prelaunch else "live_MemAvailable_bytes"]
        and usage.ru_maxrss*1024 <= LIMITS["RSS_bytes"] and usage.ru_utime+usage.ru_stime <= 60, "Complete phase/private/global resource bounds")
    return {"code_bytes": code, "project_bytes": project, "remaining_project_bytes": future, "root_free_bytes": free,
        "remaining_private_bytes": remaining_private, "MemAvailable_bytes": memory, "CPU_seconds": usage.ru_utime+usage.ru_stime}


def run(protocol, expected):
    plan = read(protocol); require_plan(plan); authenticate(plan)
    need(digest(protocol) == expected, "Frozen opaque protocol changed")
    verify_approvals(plan)
    output = ROOT/RESULT
    need(not PRIVATE.exists() and not PRIVATE.is_symlink() and not output.exists() and not output.is_symlink(), "Fresh archive outputs required")
    os.umask(0o077); os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0,0)); resource.setrlimit(resource.RLIMIT_CPU, (60,60))
    before = resources(plan, prelaunch=True); started = time.monotonic(); PRIVATE.mkdir(mode=0o700)
    result = {"schema": "mcf10a_processed_source_access_result_v1", "passed": False, "failure": None,
        "protocol_sha256": expected, "input_sha256": plan["input_sha256"], "approval_sha256": plan["approval_sha256"],
        "metadata_contract_sha256": plan["metadata_contract_sha256"], "resources_before": before,
        "completed_archives": [], "archive_results": [], "unattempted_archives": [n for n,_ in ARTIFACTS],
        "HEAD_verified": False, "archive_extraction_or_recursive_container_or_schema_ID_license_numeric_interpretation": False}
    full = []; expanded = records = 0
    try:
        contract = contracts(); need(contract_digest(contract) == plan["metadata_contract_sha256"], "Frozen official metadata contract changed")
        opener = urllib.request.build_opener(NoRedirect())
        for item in contract["archives"]:
            authenticate(plan); resources(plan); name, size, url = item["name"], item["bytes"], item["url"]
            reserve_archive_write(PRIVATE, size)
            need(time.monotonic()-started < 60, "Archive stage wall budget")
            result["unattempted_archives"].remove(name); response = None
            try:
                deadline = min(time.monotonic()+15., started+60.)
                with transport_deadline(deadline):
                    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "vhcell-opaque-source-audit/1"})
                    try: response = opener.open(request, timeout=min(15., max(.001, deadline-time.monotonic())))
                    except urllib.error.HTTPError as error: response = error
                    transport = preserve_response(response, PRIVATE/name, url, size)
            except Exception as error:
                if not (PRIVATE/name).exists():
                    with os.fdopen(os.open(PRIVATE/name, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "wb"): pass
                transport = {"passed": False, "method": "GET", "attempts": 1, "requested_url": url, "status": None, "body_complete": False,
                    "bytes": (PRIVATE/name).stat().st_size, "sha256": digest(PRIVATE/name), "request_error": type(error).__name__+": "+str(error)}
            finally:
                if response is not None: response.close()
            entry = {"name": name, "transport": transport}; full.append(entry)
            public = {"name": name, **transport}; result["archive_results"].append(public)
            need(transport["passed"], "First archive transport/count failure; no further GETs")
            validation = inspect_tgz(PRIVATE/name, maximum_expanded=MAX_EXPANDED-expanded, maximum_records=MAX_RECORDS-records)
            entry["validation"] = validation; expanded += validation["expanded_bytes"]; records += validation["member_count"]
            public["validation"] = {k:v for k,v in validation.items() if k != "members"}
            public["validation"]["member_inventory_sha256"] = contract_digest(validation["members"])
            result["completed_archives"].append(name)
            need(time.monotonic()-started <= 60., "Archive stage total wall budget")
        result["passed"] = True
    except Exception as error: result["failure"] = {"type": type(error).__name__, "message": str(error)}
    inventory = {"schema": "mcf10a_opaque_archive_inventory_v1", "protocol_sha256": expected, "input_sha256": plan["input_sha256"],
        "metadata_contract_sha256": plan["metadata_contract_sha256"], "archives": full, "completed_archives": result["completed_archives"],
        "unattempted_archives": result["unattempted_archives"], "failure": result["failure"], "extraction_or_member_interpretation": False}
    try:
        payload = encoded(inventory); need(len(payload) <= INVENTORY_CAP, "Bounded private inventory")
        block = os.statvfs(PRIVATE).f_frsize; used = private_inventory(PRIVATE)
        need(max(used["logical_bytes"], used["allocated_bytes"])+((len(payload)+block-1)//block)*block+block <= PRIVATE_CAP, "Inventory allocation reserve")
        with os.fdopen(os.open(PRIVATE/"inventory.json", os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "wb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        result["inventory_file_sha256"] = digest(PRIVATE/"inventory.json")
        authenticate(plan); verify_approvals(plan); need(digest(protocol) == expected, "Protocol changed after acquisition")
        result["all_public_pins_unchanged_after"] = True; result["resources_after"] = resources(plan)
    except Exception as error: result.update(passed=False, final_error=type(error).__name__+": "+str(error))
    try: result["private_journal"] = {"path": str(PRIVATE), **private_inventory(PRIVATE), "maximum_bytes": PRIVATE_CAP}
    except Exception as error: result.update(passed=False, private_inventory_error=type(error).__name__+": "+str(error))
    result["elapsed_seconds"] = time.monotonic()-started
    payload = encoded(result)
    if len(payload) > RESULT_CAP:
        result = {k:result[k] for k in ("schema", "protocol_sha256", "input_sha256", "approval_sha256", "metadata_contract_sha256")}
        result.update(passed=False, failure={"type":"ResultCapError", "message":"Candidate result exceeded cap; all raw prefixes remain private."},
            unretained_candidate_bytes=len(payload), unretained_candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(result)
    spent = sum((ROOT/n).stat().st_size for n in plan["phase_files"] if (ROOT/n).is_file())
    need(len(payload) <= RESULT_CAP and spent+len(payload) <= plan["maximum_code_bytes"], "Hard result/complete-phase cap; raw prefixes retained")
    with os.fdopen(os.open(output, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "wb") as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({"passed": result["passed"], "result_sha256": digest(output), "bytes": len(payload)}))
    return int(not result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True); parser.add_argument("--sha256", required=True)
    args = parser.parse_args(); raise SystemExit(run(args.run, args.sha256))
