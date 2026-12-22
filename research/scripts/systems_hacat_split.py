"""Study 786. Separate nested training and assessment outcomes for the two HaCaT sites."""
import json
import sys
import time
from urllib.request import build_opener, HTTPRedirectHandler, Request

import numpy as np

from scripts import systems_hacat_reader as reader
from scripts import systems_serum_roster as reference
from scripts.systems_polymerase_controls import folds
from scripts.systems_promoters_issue import digest, inventory
from scripts.systems_serum_reader import BASE, REPO, require, safe


PLAN = "d48e5af53227e2a6db389ab268624755be25345bebb1d96a3317ac8f7ee1f6b1"
SOURCE = "5d86f767ad0642432a6d62757efdd946538506516ea78890056a5c5c5e7e36b8"
DESIGN = "48b34717d8feb5055bf505d9f8ba076184c0f216f6a07f1caa2c834d934394d6"
READER = "f28637e12af182dc2e04b958776ac97ac691966ba56ee52a7b67d3df455c41cd"
ROOT = BASE/"2026-12-18-systems-hacat-split"
SITES = ("Nanyang","Emory")
PAIRS = ("01","02","03","12","13","23")
OUTER = ("0","1","2","3")
MIN_GENES, MIN_CHROMOSOMES = 10000, 20
CODE = ("docs/repeat_systems_hacat_split_plan.md","scripts/systems_hacat_split.py",
        "tests/test_systems_hacat_split.py","scripts/systems_hacat_reader.py",
        "scripts/systems_serum_reader.py","scripts/systems_serum_roster.py",
        "scripts/systems_oxygen_roster.py","scripts/systems_polymerase_controls.py",
        "scripts/systems_promoters_issue.py","scripts/systems_proteostasis_issue.py",
        "scripts/systems_cell_issue.py","scripts/systems_cell_bridge.py",
        "src/vhcell/systems_cell.py","src/vhcell/systems_promoters.py",
        "src/vhcell/systems_proteostasis.py","src/vhcell/systems_regulation.py",reader.DESIGN)


def stamp():
    return {path:digest(safe(REPO,path)) for path in CODE}


def axes():
    """Only these three arrays from the pinned 746 train0 member."""
    path = inventory(BASE/"2026-12-18-systems-egf-folds/issued",SOURCE,["train0.npz"])["train0.npz"]
    with np.load(path,allow_pickle=False) as saved:
        axis = {key:saved[key] for key in ("genes","chromosome","fold")}
    ref = reference.reference()
    require(np.array_equal(axis["genes"],ref.genes)
            and np.array_equal(axis["chromosome"],ref.chromosome)
            and np.array_equal(axis["fold"],folds(axis["chromosome"])),"Unexpected coding axis")
    return axis


def scale(selected):
    require((selected>0).any(axis=0).all(),"No positive training value")
    result = np.nanmedian(np.where(selected>0,selected,np.nan),axis=0)
    require(np.isfinite(result).all() and (result>0).all(),"Invalid training scale")
    return result


def outcome(selected,normalizer,indices=(0,1,2)):
    levels = (selected[:,:,indices]/normalizer[:,indices]).mean(axis=2)
    values = np.log2((levels[:,1]+.1)/(levels[:,0]+.1))
    require(np.isfinite(values).all(),"Invalid normalized outcome")
    return values


def partition(values,chromosome):
    """Fit six per-sample scales for each exclusion. Never share them between laboratories."""
    n = len(values)
    require(values.shape==(n,2,3) and np.shape(chromosome)==(n,)
            and values.dtype.kind in "fiu" and not np.isinf(values).any()
            and not (values<0).any(),"Invalid measurements")
    chromosome = np.asarray(chromosome)
    group = folds(chromosome)
    complete = np.isfinite(values).all(axis=(1,2))
    require(complete.sum()>=MIN_GENES and len(set(chromosome[complete]))>=MIN_CHROMOSOMES
            and set(group[complete])==set(range(4)),"Insufficient technical coverage")
    training, scales = {}, {}
    for key in (*PAIRS,*OUTER):
        keep = complete & ~np.isin(group,list(map(int,key)))
        scales[key] = scale(values[keep])
        y = np.full(n,np.nan)
        y[keep] = outcome(values[keep],scales[key])
        training[key] = dict(y=y)

    test = dict(y=np.full(n,np.nan),omit=np.full((3,n),np.nan),single=np.full((3,n),np.nan))
    for outer in OUTER:
        # A calibration gene is scored using the exact normalization of its pair forecast.
        calibration = np.full(n,np.nan)
        for inner in OUTER:
            if inner!=outer:
                pair = "".join(sorted((outer,inner)))
                selected = complete & (group==int(inner))
                calibration[selected] = outcome(values[selected],scales[pair])
        training[outer]["calibration"] = calibration
        held = complete & (group==int(outer))
        raw, normalizer = values[held], scales[outer]
        test["y"][held] = outcome(raw,normalizer)
        for j in range(3):
            others = [k for k in range(3) if j!=k]
            test["omit"][j,held] = outcome(raw,normalizer,others)
            test["single"][j,held] = outcome(raw,normalizer,[j])
    return training,test


def write(path,record):
    with path.open("x") as stream:
        print(json.dumps(record,indent=2,sort_keys=True,allow_nan=False),file=stream)
    return digest(path)


def issue(root,axis,packets,locks,*,synthetic):
    require(set(packets)==set(SITES) and set(locks)=={"787","788"},"Incomplete release")
    folder, private = root/"issued", root/"private"
    private.mkdir(mode=0o700,exist_ok=True)
    require(set(axis)=={"genes","chromosome","fold"}
            and np.array_equal(axis["fold"],folds(axis["chromosome"])),"Wrong axes")
    prepared, diagnostics = {}, {}
    for site in SITES:
        packet = packets[site]
        require(np.array_equal(packet["genes"],axis["genes"]),"Different coding order")
        diagnostics[site] = packet["diagnostics"]
        training,test = partition(packet["values"],axis["chromosome"])
        for key,payload in training.items():
            prepared[site+key+".npz"] = payload
        prepared[site+"_test.npz"] = test

    folder.mkdir()
    files = {}
    for name,payload in prepared.items():
        path = folder/name
        fields = axis | payload
        with path.open("xb") as stream:
            np.savez_compressed(stream,**fields)
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved)==set(fields),"Changed packet fields")
            for key,expected in fields.items():
                require(np.array_equal(saved[key],expected,equal_nan=expected.dtype.kind=="f"),
                        "Serialized packet mismatch")
        files[name] = digest(path)
    write(private/"diagnostics.json",diagnostics)
    with (private/"SHA256SUMS").open("x") as stream:
        for path in sorted(private.iterdir()):
            if path.name!="SHA256SUMS":
                print(digest(path),path.name,sep="  ",file=stream)
    return write(folder/"issued.json",dict(study=786,plan=PLAN,code=stamp(),source=SOURCE,
                 design=DESIGN,locks=locks,synthetic=synthetic,files=files))


def verify_locks(roots,pins):
    require(set(roots)==set(pins)=={"786","787","788"},"Incomplete freeze")
    for study,path in roots.items():
        require(digest(safe(path,"frozen.sha256"))==pins[study],"Changed freeze")


def preflight(pins):
    roots = {"786":ROOT,"787":ROOT.with_name("2026-12-18-systems-hacat-predictions"),
             "788":ROOT.with_name("2026-12-18-systems-hacat-test")}
    verify_locks(roots,pins)
    frozen = {}
    for line in (ROOT/"frozen.sha256").read_text().splitlines():
        pin,name = line.split("  ",1)
        require(name not in frozen and digest(safe(ROOT,name))==pin,"Changed freeze member")
        frozen[name] = pin
    code = stamp()
    require(all(frozen["repo/"+path]==pin for path,pin in code.items())
            and code[CODE[0]]==frozen["plan.md"]==PLAN and code[reader.DESIGN]==DESIGN
            and code["scripts/systems_hacat_reader.py"]==READER,"Changed protocol")
    return reader.specification()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError("Unexpected redirect")


def transfer(response,url,meta):
    fields = response.headers
    require(response.status==200 and response.url==url
            and "Content-Range" not in fields and "Location" not in fields
            and fields.get_all("Content-Encoding",["identity"])==["identity"]
            and fields.get_all("Content-Length")==[str(meta["size"])]
            and fields.get_all("Last-Modified")==[meta["modified"]]
            and len(fields.get_all("Content-Disposition",[]))<=1
            and fields.get_filename() in (None,url.split("/")[-1]),"Unexpected source or headers")
    raw = response.read(meta["size"]+1)
    require(len(raw)==meta["size"],"Wrong object length")
    return raw


def release(pins):
    """Only after independent authorization with all three sealed manifests."""
    specs = preflight(pins)
    axis = axes()
    private = ROOT/"private"
    require(not private.exists() and not (ROOT/"issued").exists(),"Existing acquisition")
    opener = build_opener(NoRedirect())
    sources, packets = {}, {}
    for site,files in specs.items():
        bodies = {}
        for url,meta in files.items():
            time.sleep(.65)
            request = Request(url,headers={"Accept-Encoding":"identity","User-Agent":"VirtualCell-study786/1"})
            with opener.open(request,timeout=180) as response:
                bodies[url] = transfer(response,url,meta)
        sources[site] = reader.authenticate(site,bodies)
        packets[site] = bodies
    preflight(pins)
    private.mkdir(mode=0o700)
    write(private/"sources.json",dict(locks=pins,sites=sources))
    for site,bodies in packets.items():
        saved = {}
        for url,body in bodies.items():
            path = private/url.split("/")[-1]
            with path.open("xb") as stream:
                stream.write(body)
            saved[url] = path.read_bytes()
        require(reader.authenticate(site,saved)==sources[site],"Raw member changed")
        packets[site] = reader.parse_site(site,saved)
    preflight(pins)
    return issue(ROOT,axis,packets,{k:pins[k] for k in ("787","788")},synthetic=False)


if __name__=="__main__":
    print(release(dict(zip(("786","787","788"),sys.argv[1:],strict=True))))
