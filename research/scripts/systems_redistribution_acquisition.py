"""Study 796. Authenticate and align complete RNA panels after a three-study freeze."""
import hashlib
import json
import sys
import time
from urllib.request import build_opener, HTTPRedirectHandler, Request

import numpy as np

from scripts import systems_redistribution_reader as reader
from scripts import systems_serum_roster as reference
from scripts.systems_serum_reader import BASE, REPO, require, safe


PLAN = "13c5f466554092351ef3b163c9f3f873fafb9f47cb4bfc8a9c81c66b59ac62cc"
DESIGN = "b6c37d00836b544f5353130ef088280d1e6580a1c738612efca0d4378e0bd938"
READER = "086c410a3676b3fb802690df371d84dcaab0cfe1c8771c5a0ab8f0f07d25783b"
ROOT = BASE/"2026-12-18-systems-redistribution-acquisition"
SITES = ("Colorado","Karolinska")
MIN_GENES, MIN_CHROMOSOMES = 10000, 20
CODE = ("docs/repeat_systems_redistribution_acquisition_plan.md",
        "scripts/systems_redistribution_acquisition.py","tests/test_systems_redistribution_acquisition.py",
        "scripts/systems_redistribution_reader.py","scripts/systems_hacat_reader.py",
        "scripts/systems_oxygen_roster.py","scripts/systems_serum_reader.py",
        "scripts/systems_serum_roster.py",reader.DESIGN)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stamp():
    return {key:digest(safe(REPO,key)) for key in CODE}


def write(path,record):
    with path.open("x") as stream:
        print(json.dumps(record,indent=2,sort_keys=True,allow_nan=False),file=stream)
    return digest(path)


def preflight(pins):
    require(set(pins)=={"796","797","798"},"Incomplete freeze")
    for study,tag in (("796","acquisition"),("797","forecast"),("798","assessment")):
        folder = ROOT.with_name("2026-12-18-systems-redistribution-"+tag)
        require(digest(safe(folder,"frozen.sha256"))==pins[study],"Changed freeze")
    frozen = {}
    for line in (ROOT/"frozen.sha256").read_text().splitlines():
        pin,name = line.split("  ",1)
        require(name not in frozen and digest(safe(ROOT,name))==pin,"Changed member")
        frozen[name] = pin
    code = stamp()
    require(all(frozen.get("repo/"+key)==pin for key,pin in code.items())
            and code[CODE[0]]==frozen.get("plan.md")==PLAN and code[reader.DESIGN]==DESIGN
            and code["scripts/systems_redistribution_reader.py"]==READER,"Changed procedure")
    return reader.specification()


def common_axis(packets,ref):
    require(set(packets)==set(SITES),"Both experiments required")
    n = len(ref.genes)
    require(n==len(set(ref.genes))==len(ref.chromosome),"Ambiguous reference")
    shared = np.ones(n,dtype=bool)
    for site in SITES:
        packet = packets[site]
        counts = packet["values"]
        require(np.array_equal(packet["genes"],ref.genes)
                and counts.shape==(n,2,2,3) and counts.dtype==np.float64,"Unexpected axes")
        present = np.isfinite(counts).all(axis=(1,2,3))
        require(np.isnan(counts[~present]).all(),"Partially missing or infinite measurements")
        observed = counts[present]
        require((observed>=0).all() and (observed<2**53).all()
                and np.array_equal(observed,np.floor(observed)),"Invalid count")
        # Only technical presence determines membership. Keep complete measured zeros.
        shared &= present
    common = np.flatnonzero(shared).astype(np.int64)
    require(len(common)>=MIN_GENES and len(set(np.asarray(ref.chromosome)[common]))>=MIN_CHROMOSOMES,
            "Insufficient shared coverage")
    return common


def issue(root,packets,ref,pins,*,synthetic):
    common = common_axis(packets,ref)
    private,folder = root/"private",root/"issued"
    folder.mkdir(mode=0o700)
    files = {}
    for site in SITES:
        raw = packets[site]["values"][common]
        path = folder/(site+".npz")
        with path.open("xb") as stream:
            np.savez_compressed(stream,common=common,raw=raw)
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved)=={"common","raw"} and np.array_equal(saved["common"],common)
                    and np.array_equal(saved["raw"],raw),"Serialized packet mismatch")
        files[path.name] = digest(path)
    write(private/"diagnostics.json",{site:packets[site]["diagnostics"] for site in SITES})
    with (private/"SHA256SUMS").open("x") as stream:
        for path in sorted(private.iterdir()):
            if path.name!="SHA256SUMS":
                print(digest(path),path.name,sep="  ",file=stream)
    if not synthetic:
        preflight(pins)
    return write(folder/"issued.json",dict(study=796,plan=PLAN,code=stamp(),synthetic=synthetic,
                 lock=pins["796"],locks={k:pins[k] for k in ("797","798")},files=files))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("Unexpected redirect")


def transfer(response,url,meta):
    fields = response.headers
    require(response.status==200 and response.url==url
            and not {"content-range","location","transfer-encoding"}.intersection(k.lower() for k in fields)
            and fields.get_all("Content-Encoding",["identity"])==["identity"]
            and fields.get_all("Content-Length")==[str(meta["size"])]
            and fields.get_all("Last-Modified")==[meta["modified"]]
            and len(fields.get_all("Content-Disposition",[]))<=1
            and fields.get_filename() in (None,url.split("/")[-1]),"Unexpected source or headers")
    raw = response.read(meta["size"]+1)
    require(len(raw)==meta["size"],"Wrong object length")
    return raw


def preserve(root,bodies,pins,*,synthetic):
    """Authenticate in memory, then authenticate the saved bytes before any row decoding."""
    require(set(bodies)==set(SITES) and not (root/"issued").exists(),"Incomplete or existing release")
    sources = {site:reader.authenticate(site,bodies[site]) for site in SITES}
    if not synthetic:
        require(root==ROOT,"Unexpected official directory")
        preflight(pins)
    private = root/"private"
    private.mkdir(mode=0o700)
    write(private/"sources.json",dict(locks=pins,sites=sources,synthetic=synthetic))
    packets = {}
    for site in SITES:
        [(url,body)] = bodies[site].items()
        path = private/url.split("/")[-1]
        with path.open("xb") as stream:
            stream.write(body)
        saved = {url:path.read_bytes()}
        require(reader.authenticate(site,saved)==sources[site],"Raw member changed")
        packets[site] = reader.parse_site(site,saved)
    return issue(root,packets,reference.reference(),pins,synthetic=synthetic)


def release(pins):
    """Administrative entry point after separate approval and all three signed manifests."""
    specs = preflight(pins)
    require(not (ROOT/"private").exists() and not (ROOT/"issued").exists(),"Existing acquisition")
    reference.reference()  # Check the atlas and HGNC hashes before any source contact.
    opener = build_opener(NoRedirect())
    bodies = {}
    for site in SITES:
        [(url,meta)] = specs[site].items()
        request = Request(url,headers={"Accept-Encoding":"identity","User-Agent":"VirtualCell-study796/1"})
        time.sleep(.65)
        with opener.open(request,timeout=180) as response:
            bodies[site] = {url:transfer(response,url,meta)}
    return preserve(ROOT,bodies,pins,synthetic=False)


if __name__=="__main__":
    print(release(dict(zip(("796","797","798"),sys.argv[1:],strict=True))))
