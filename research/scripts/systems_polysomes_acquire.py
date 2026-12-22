"""Study 710. Offline integrity checks and separately authorized private 707 acquisition."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urljoin
import zlib

import numpy as np

from scripts import systems_polysomes_staging as stage
from scripts.systems_polysomes_platform import require

REPO = Path(__file__).resolve().parents[1]
BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
LIVE = BASE/"2026-12-18-systems-polysomes-frozen-data"
LOCK = BASE/"2026-12-18-systems-polysomes-context-test/lock.json"
SPEC = "1cd8882c06303890a728a5ef1879e4bea7ff138b64c6abd55f2838a0b176df22"
PLAN = "884981d127fa3d56e07f31a41a392465de86285b8c2a5d10ed94dd7b4dc6ed06"
SITES = ("Trento","Brown")
LIMIT = stage.MAX_BYTES
PROTOCOL = "docs/repeat_systems_polysomes_context_test_plan.md"
REQUIRED = (
    *(f"docs/repeat_systems_polysomes_{name}_plan.md"
      for name in ("context_test","context","context_score","acquire","staging")),
    *(f"scripts/systems_polysomes_{name}.py"
      for name in ("acquire","context","context_score","staging","platform")),
    "src/vhcell/systems_polysomes_context.py","src/vhcell/systems_field.py",
)
ARCHIVES = (
    *(f"2026-12-18-systems-{name}/issued/issued.json"
      for name in ("polysomes-staging","polysomes-platform","polysomes-roster","estradiol","architecture")),
    "2026-12-18-systems-polysomes-roster/issued/roster.npz",
)
PINS = (SPEC,stage.PINS["702"],stage.PINS["705"],
        "6dc8d2b193c690df28981410972df2465427a3132c1b7d75dd03194476dba0bc",
        "1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b",
        stage.PINS["roster"])
GSM = re.compile(rb"G\x00?S\x00?M\x00?(?:[0-9]\x00?){5,}",re.IGNORECASE)


def normal():
    while sys.platform=="darwin" and subprocess.check_output(
            ["/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
        time.sleep(8)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def safe(root,key):
    path = root/key
    require(key and not Path(key).is_absolute() and ".." not in Path(key).parts
            and Path(key).as_posix()==key and path.resolve()==path and path.is_file(),"Bad file path")
    return path


def receipt(path,pin):
    def unique(items):
        require(len(items)==len(dict(items)),"Repeated receipt key")
        return dict(items)
    require(path.resolve()==path and path.is_file(),"Unexpected receipt path")
    raw = path.read_bytes()
    require(digest(raw)==pin,"Receipt digest mismatch")
    return json.loads(raw,object_pairs_hook=unique)


def verify_lock(doc,repo,base):
    methods = doc["methods"]
    require(doc["study"]==711 and doc["sites"]==list(SITES) and isinstance(methods,list)
            and all(isinstance(m,str) and m for m in methods) and len(methods)==len(set(methods))
            and {"integrated","704.recruitment","696.joint"}<=set(methods),"Incorrect analysis")
    for group,root,needed in [("files",repo,REQUIRED),("archives",base,ARCHIVES)]:
        mapping = doc[group]
        require(isinstance(mapping,dict) and set(needed)<=set(mapping),"Incomplete lock")
        for key,pin in mapping.items():
            require(sha(safe(root,key))==pin,"Changed locked file")
    require(doc["protocol"]==doc["files"][PROTOCOL],"Protocol mismatch")


def filename(site,entry):
    platform,suffix = {"Trento":("GPL6480",".txt.gz"),"Brown":("GPL6244",".CEL.gz")}[site]
    gsm = entry["gsm"]
    name = gsm+suffix
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
    require(re.fullmatch(r"GSM[0-9]{6,}",gsm) and entry["platform"]==platform
            and entry["url"]==url,"Wrong accession path")
    return name


def specification():
    spec = receipt(BASE/ARCHIVES[0],SPEC)
    require(spec["study"]==707 and spec["code"]==sha(Path(stage.__file__))
            and spec["parents"]==stage.PINS and spec["plan"]==stage.PLAN
            and set(spec["sites"])==set(SITES),"Unverified specification")
    seen = set()
    for site in SITES:
        files = spec["sites"][site]["files"]
        roles = stage.identifiers(site)
        _,roster = stage.load_maps(BASE,site)
        require(len(files)==roles.size and roster["common"].sum()==16150,"Invalid coverage")
        for pos,entry in zip(np.ndindex(roles.shape),files,strict=True):
            i,j,k = pos
            filename(site,entry)
            require(entry["gsm"]==roles[pos] and entry["gsm"] not in seen
                    and entry["condition"]==("reference","E2")[j] and entry["replicate"]==i+1
                    and entry["arm"]==("total","poly")[k],"Assignment mismatch")
            seen.add(entry["gsm"])
    require(len(seen)==28,"Incomplete roster")
    return spec["sites"]


def preflight(pin):
    """No connection or remote metadata access. Authenticate every listed dependency."""
    lock = receipt(LOCK,pin)
    verify_lock(lock,REPO,BASE)
    require(lock["files"]["docs/repeat_systems_polysomes_acquire_plan.md"]==PLAN
            and all(lock["archives"][key]==stamp for key,stamp in zip(ARCHIVES,PINS,strict=True)),
            "Incorrect release pins")
    return specification()


def labels_match(body,gsm):
    require(all(m[0].replace(b"\0",b"").upper()==gsm.encode() for m in GSM.finditer(body)),
            "Conflicting accession in supplied bytes")


def inspect_body(raw,gsm,seen):
    """Require one CRC-checked gzip member and reject byte and decoded duplicates."""
    require(isinstance(raw,bytes) and 0<len(raw)<=LIMIT,"Unexpected compressed length")
    z = zlib.decompressobj(wbits=31)
    try:
        plain = z.decompress(raw,LIMIT+1)
    except zlib.error as exc:
        raise ValueError("Invalid gzip") from exc
    require(0<len(plain)<=LIMIT and z.eof and not z.unused_data and not z.unconsumed_tail,
            "Incomplete, oversized or trailing gzip content")
    if raw[3]&8:
        start = 10 if not raw[3]&4 else 12+int.from_bytes(raw[10:12],"little")
        labels_match(raw[start:raw.index(b"\0",start)],gsm)
    labels_match(plain,gsm)
    packed,unpacked = digest(raw),digest(plain)
    require(packed not in seen[0] and unpacked not in seen[1],"Duplicate array")
    seen[0].add(packed)
    seen[1].add(unpacked)
    return unpacked


def read_response(reply,url,gsm):
    headers = reply.headers
    require(reply.status==200 and reply.url==url and "Content-Range" not in headers,
            "Unexpected transport")
    for key in ("Content-Location","Content-Encoding","Content-Length","Content-Disposition"):
        require(len(headers.get_all(key,[]))<=1,"Ambiguous transport headers")
    require(headers.get("Content-Encoding","identity").lower()=="identity"
            and urljoin(url,headers.get("Content-Location",""))==url
            and headers.get_filename() in (None,url.rsplit("/",1)[1]),"Conflicting transport metadata")
    for value in headers.values():
        labels_match(value.encode("utf-8"),gsm)
    expected = headers.get("Content-Length")
    require(expected is None or 0<int(expected)<=LIMIT,"Unexpected announced length")
    raw = reply.read(LIMIT+1)
    require(0<len(raw)<=LIMIT and (expected is None or len(raw)==int(expected)),"Short or long transfer")
    return raw


def serialize(packet):
    stream = BytesIO()
    np.savez_compressed(stream,**{k:packet[k] for k in sorted(packet)})
    return stream.getvalue()


def read_npz(path,pin):
    require(path.resolve()==path and path.is_file() and sha(path)==pin,"Packet drift")
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==len(set(f.files)),"Repeated packet field")
        return dict(f)


def private_file(path,value):
    with path.open("xb") as f:
        f.write(value)


def private_path(site):
    return f"score_only/{site}.npz"


def _issue(instance,sites,pull,*,pin=None):
    """Use the same stage and recovery checks on real or simulated source bytes."""
    live = pin is not None
    require(instance==instance.resolve() and (instance==LIVE)==live,"Incorrect instance path")
    instance.mkdir(mode=0o700)
    (instance/"score_only").mkdir(mode=0o700)
    files,payloads,seen = {},{},(set(),set())
    for site in SITES:
        (instance/"raw"/site).mkdir(mode=0o700,parents=True)
        for entry in sites[site]["files"]:
            normal()
            key = f"raw/{site}/"+filename(site,entry)
            blob = pull(site,entry)
            payloads[key] = inspect_body(blob,entry["gsm"],seen)
            files[key] = digest(blob)
            private_file(instance/key,blob)
    # No measured value is decoded until every physical file is present and authentic.
    for site in SITES:
        normal()
        design,roster = stage.load_maps(BASE,site)
        raw = {}
        for entry in sites[site]["files"]:
            key = f"raw/{site}/"+filename(site,entry)
            blob = safe(instance,key).read_bytes()
            require(digest(blob)==files[key],"Changed raw file")
            raw[entry["gsm"]] = blob
        packet = stage.stage(site,raw,design,roster)
        del raw
        key = private_path(site)
        encoded = serialize(packet)
        private_file(instance/key,encoded)
        files[key] = digest(encoded)
    doc = dict(study=710,mode="live" if live else "synthetic",plan=PLAN,code=sha(Path(__file__)),
               lock=pin,specification=SPEC,sites=list(SITES),files=files,payload_sha256=payloads)
    _verify(instance,doc,sites)
    if live:
        preflight(pin)
    result = instance/"issued.json"
    private_file(result,(json.dumps(doc,indent=2,sort_keys=True)+"\n").encode())
    return sha(result)


def _verify(instance,doc,sites):
    """Independently reopen every raw file and derive the packet by the split API."""
    seen = (set(),set())
    expected = set()
    for site in SITES:
        normal()
        design,roster = stage.load_maps(BASE,site)
        raw = {"reference":{},"E2":{}}
        names = set()
        for entry in sites[site]["files"]:
            name,gsm = filename(site,entry),entry["gsm"]
            key = f"raw/{site}/"+name
            names.add(name)
            expected.add(key)
            body = safe(instance,key).read_bytes()
            require(digest(body)==doc["files"][key] and
                    inspect_body(body,gsm,seen)==doc["payload_sha256"][key],"Source hash mismatch")
            raw[entry["condition"]][gsm] = body
        require(set(os.listdir(instance/"raw"/site))==names,"Unexpected source file")
        controls = stage.baseline(site,raw["reference"],design,roster)
        duplicate = stage.finish(controls,raw["E2"],design)
        del raw
        key = private_path(site)
        repeated = digest(serialize(duplicate))
        require(repeated==doc["files"][key],"Non-deterministic payload")
        packet = read_npz(safe(instance,key),repeated)
        require(set(packet)==set(duplicate),"Incorrect packet fields")
        for k,v in duplicate.items():
            same = np.array_equal(packet[k],v,equal_nan=v.dtype.kind=="f")
            require(packet[k].dtype==v.dtype and same,"Packet changed")
        for idx,gsm in np.ndenumerate(packet["ids"]):
            raw_key = next(k for k in expected if Path(k).name.startswith(str(gsm)+"."))
            require(packet["raw_sha256"][idx]==doc["files"][raw_key] and
                    packet["payload_sha256"][idx]==doc["payload_sha256"][raw_key],"GSM binding drift")
    packets = {private_path(site) for site in SITES}
    require(set(doc["payload_sha256"])==expected and set(doc["files"])==expected|packets
            and set(os.listdir(instance/"raw"))==set(SITES)
            and set(os.listdir(instance/"score_only"))=={Path(k).name for k in packets},
            "Unexpected archive entries")


def _live_receipt(instance,pin):
    require(instance==LIVE and instance.resolve()==LIVE,"Wrong private instance")
    doc = receipt(instance/"issued.json",pin)
    require(doc["study"]==710 and doc["mode"]=="live" and doc["plan"]==PLAN
            and doc["code"]==sha(Path(__file__)) and doc["specification"]==SPEC
            and doc["sites"]==list(SITES) and re.fullmatch("[0-9a-f]{64}",doc["lock"]),
            "Wrong release")
    return doc


def load_packet(instance,site,pin):
    """Trusted orchestration only. A complete packet must never be given to a learner."""
    require(site in SITES,"Unknown study site")
    instance = Path(instance)
    doc = _live_receipt(instance,pin)
    key = private_path(site)
    packet = read_npz(safe(instance,key),doc["files"][key])
    require(str(packet["site"])==site and np.array_equal(packet["ids"],stage.identifiers(site)),
            "Incorrect site or assignments")
    return packet


def acquire(pin,*,authorize=False):
    """The sole transport path. Never accept a URL or alternative root from the caller."""
    require(authorize is True,"Explicit acquisition authorization required")
    sites = preflight(pin)
    from urllib.request import build_opener, HTTPRedirectHandler, Request
    from urllib.error import HTTPError, URLError

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):
            return None

    opener = build_opener(NoRedirect)

    def transfer(site,entry):
        filename(site,entry)
        url = entry["url"]
        request = Request(url,headers={"Accept-Encoding":"identity"})
        for attempt in range(3):
            try:
                with opener.open(request,timeout=90) as reply:
                    return read_response(reply,url,entry["gsm"])
            except HTTPError as exc:
                if exc.code not in (429,500,502,503,504) or attempt==2:
                    raise
            except (URLError,TimeoutError):
                if attempt==2:
                    raise
            time.sleep(2**attempt)
    return _issue(LIVE,sites,transfer,pin=pin)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["preflight","acquire","verify"])
    parser.add_argument("pin",help="SHA256 of 711 lock, or of issued.json for verify")
    parser.add_argument("--authorize-live-710",action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    normal()
    if args.command=="acquire":
        try:
            print(acquire(args.pin,authorize=args.authorize_live_710))
        except Exception as error:
            # Raw decoder errors can include the rejected numerical token.
            raise SystemExit("Acquisition blocked: "+type(error).__name__) from None
    elif args.command=="preflight":
        preflight(args.pin)
        print("Verified 711 lock offline")
    else:
        doc = _live_receipt(LIVE,args.pin)
        _verify(LIVE,doc,preflight(doc["lock"]))
        print("Verified both private packets offline")
