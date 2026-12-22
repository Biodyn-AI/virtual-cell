"""Study 838. Separate acquisition and release of scored counts and visible triples."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from scripts import systems_oxygen_roster as roster
from scripts import systems_polysome_candidate_reader as candidate
from scripts import systems_polysome_complete_reader as secondary
from scripts.systems_serum_reader import BASE, REPO, digest, receipt, require, safe


ROOT = BASE/"2026-12-19-systems-polysome-release"
PLAN = "df3d2bfd57b136d587e94eec649ff6c9ff1a23d14dc9677eb4c4409ba37f5d99"
CODE = ("docs/repeat_systems_polysome_release_plan.md","scripts/systems_polysome_release.py",
        "tests/test_systems_polysome_release.py")
CANDIDATE = "4c6036358ad2dd415a15d5112f47446ef362fa79671729e3d56eada78f66c73d"
SECONDARY = "f4ac1b025b2329c2d5618662c4b5112882d6ba80072b91e5f49461f6e54b3bf7"
GROUPS = {"candidate":{"Tohoku":2,"Curitiba":3,"CuritibaO":3},
          "stress":{"NCI":5,"Indiana":3},"curie":{"Curie":3}}
SOURCES = {"candidate":("Tohoku","Curitiba"),"stress":("NCI","Indiana"),"curie":("Curie",)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def encode(record):
    return (json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def save(path,record):
    with path.open("xb") as stream:
        stream.write(encode(record))
    return sha(path)


def stamp():
    return {p:sha(safe(REPO,p)) for p in CODE}


def registration(forecast,assessment,plans,*,include_secondary=True):
    """Build the exact specification to sign before any invocation with real sources."""
    for mapping in (forecast,assessment,plans):
        require(isinstance(mapping,dict) and mapping,"Missing registration")
        for path,pin in mapping.items():
            require(sha(safe(REPO,path))==pin,"Changed member of frozen registration")
    primary = candidate.stamp()
    other = secondary.stamp() if include_secondary else None
    own = stamp()
    require(digest(encode(primary))==CANDIDATE and own[CODE[0]]==PLAN
            and (other is None or digest(encode(other))==SECONDARY),"Unrecognized reader or plan")
    return dict(study=838,candidate=primary,secondary=other,release=own,
                forecast=forecast,assessment=assessment,plans=plans)


def verify(group,lock_path,lock_pin):
    """The supplied digest is external to the file. No inferred or partial registration."""
    note = receipt(Path(lock_path),lock_pin)
    require(group in GROUPS and isinstance(note,dict) and set(note)==
            {"study","candidate","secondary","release","forecast","assessment","plans"},
            "Unregistered release")
    require(group=="candidate" or note["secondary"] is not None,"Missing secondary program")
    expected = registration(note["forecast"],note["assessment"],note["plans"],
                            include_secondary=note["secondary"] is not None)
    require(note==expected,"Inconsistent lock")
    return note


def visible(raw):
    """Place only the k-th untreated input, untreated polysome and treated input in each triple."""
    return np.stack((raw[:,0,0].T,raw[:,0,1].T,raw[:,1,0].T),axis=2)


def validate(group,packets,ref):
    require(set(packets)==set(GROUPS[group]),"Unexpected site list")
    axis = None
    for site,n in GROUPS[group].items():
        packet = packets[site]
        require(set(packet)=={"common","raw"},"Unexpected packet fields")
        common,raw = packet["common"],packet["raw"]
        require(common.dtype==np.int64 and common.ndim==1 and len(common)>=10000
                and 0<=common[0] and common[-1]<len(ref.genes) and np.all(common[1:]>common[:-1])
                and (axis is None or np.array_equal(axis,common))
                and len({ref.chromosome[i] for i in common})>=20,"Incompatible coding axis")
        require(raw.dtype==np.float64 and raw.shape==(len(common),2,2,n) and np.isfinite(raw).all()
                and raw.min()>=0 and raw.max()<2**53 and np.array_equal(raw,np.floor(raw)),
                "Invalid count packet")
        axis = common
    if group=="candidate":
        require(np.array_equal(packets["Curitiba"]["raw"][:,0],packets["CuritibaO"]["raw"][:,0]),
                "Shared control mismatch")

def cached(directory,source,meta,identity,reader,fetch):
    """Retain a complete verified source across interruptions. Never replace a cache entry."""
    home = directory/source
    require(not home.is_symlink(),"Invalid source cache")
    authenticate = candidate.decode if reader is candidate else secondary.authenticate

    def record(body):
        authenticate(source,body,meta)
        origin = {k:meta[k] for k in ("url","modified","size","header_sha256","series","project")}
        return dict(**identity,source=source,origin=origin,etag=meta.get("etag"),sha256=digest(body))

    if not home.exists():
        body = fetch(source)
        note = record(body)
        work = Path(tempfile.mkdtemp(dir=directory,prefix=".part-"))
        with (work/"body.bin").open("xb") as stream:
            stream.write(body)
        save(work/"source.json",note)
        require(sha(work/"body.bin")==note["sha256"],"Source copy failed")
        work.rename(home)
    body = safe(home,"body.bin").read_bytes()
    note = record(body)
    require(safe(home,"source.json").read_bytes()==encode(note),"Untrusted cached object")
    return body,dict(note,receipt=sha(home/"source.json"))


def publish_packet(folder,name,arrays):
    path = folder/name
    with path.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    pin = sha(path)
    with np.load(path,allow_pickle=False) as archive:
        require(sorted(archive.files)==sorted(arrays),"Unexpected packet members")
        for key,x in arrays.items():
            stored = archive[key]
            require(stored.dtype==x.dtype and stored.shape==x.shape
                    and stored.tobytes()==x.tobytes(),"Damaged packet")
    return pin


def release(root,group,identity,lock_path,lock_pin,ref,synthetic_fetch):
    destination = root/group
    require(not destination.exists() and not destination.is_symlink(),"Existing group or invalid output")
    registry = root/"cache"/"registry.json"
    if not registry.exists():
        require(not registry.is_symlink(),"Invalid cache registration")
        save(registry,identity)
    require(safe(root/"cache","registry.json").read_bytes()==encode(identity),"Mixed releases")
    directory = root/"cache"/group
    require(not directory.is_symlink(),"Invalid cache directory")
    directory.mkdir(mode=0o700,exist_ok=True)
    reader = candidate if group=="candidate" else secondary
    fetch = reader.fetch if synthetic_fetch is None else synthetic_fetch
    specs = reader.specification()
    bodies,sources = {},{}
    for site in SOURCES[group]:
        bodies[site],sources[site] = cached(directory,site,specs[site],dict(identity,group=group),reader,fetch)
    packets = reader.read(bodies)
    validate(group,packets,ref)

    # Work in a separate directory and expose the group only after both inventories agree.
    work = Path(tempfile.mkdtemp(dir=root,prefix="."+group+"-"))
    private,triples = {},{}
    for path in (work/"private",work/"visible"):
        path.mkdir(mode=0o700)
    for site,packet in packets.items():
        name = site+".npz"
        private[name] = publish_packet(work/"private",name,packet)
        triples[name] = publish_packet(work/"visible",name,dict(axis=packet["common"],visible=visible(packet["raw"])))
    verify(group,lock_path,lock_pin)
    note = dict(**identity,group=group,sources=sources,private=private,visible=triples)
    pin = save(work/"issued.json",note)
    require(receipt(work/"issued.json",pin)==note and not destination.exists()
            and not destination.is_symlink(),"Invalid publication")
    work.rename(destination)
    return pin

def acquire(group,output,lock_path,lock_pin,*,synthetic_fetch=None):
    """Only an explicitly supplied test callback may enter the synthetic branch."""
    synthetic = synthetic_fetch is not None
    root = Path(output)
    require(root.is_absolute() and root.resolve()==root,"Require an absolute canonical output")
    if synthetic:
        require(BASE not in root.parents or ROOT/"synthetic" in root.parents,"Invalid rehearsal root")
    else:
        require(BASE in root.parents and ROOT not in root.parents and root!=ROOT,"Invalid real root")
    verify(group,lock_path,lock_pin)
    identity = dict(study=838,lock=lock_pin,synthetic=synthetic)
    ref = roster.reference()
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    cache = root/"cache"
    require(not cache.is_symlink(),"Invalid cache path")
    cache.mkdir(mode=0o700,exist_ok=True)
    # Serialize publishers, including two invocations for different groups using the same lock.
    fd = os.open(cache/".writer",os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"r+b") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return release(root,group,identity,lock_path,lock_pin,ref,synthetic_fetch)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)!=5 or not __debug__:
        raise ValueError("Require group, output, lock file and externally supplied SHA-256")
    print(acquire(*sys.argv[1:]),flush=True)
