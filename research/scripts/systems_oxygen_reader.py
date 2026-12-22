"""Study 768. Parse two locked polysome contrasts without any built-in network access."""
import hashlib
from pathlib import Path

import numpy as np

from scripts.systems_serum_reader import digest, number, receipt, require, rows, safe, unpack


REPO = Path(__file__).resolve().parents[1]
BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
DESIGN = "2026-12-18-systems-oxygen-design/issued.json"
DESIGN_PIN = "c4a5bb382c18677958f2c604c19567c6f2c3cf234b15d1f1d2ef18739a940e0b"
MAPPING = "results/systems_oxygen_design_mapping.json"
MAPPING_PIN = "bd272ceaee13f73721fb881f301c36235eca148745482b2f166c1b8c4a89d83b"
PLAN = "docs/repeat_systems_oxygen_reader_plan.md"
PLAN_PIN = "d7caf58a10784791c70f5f121c7a73d944c7de0722c14a3d3a865d5bf47d26bb"
SCRIPT = "scripts/systems_oxygen_reader.py"
SHARED = "scripts/systems_serum_reader.py"
SHARED_PIN = "f0c71ed7040059ab147696b3b90498b646665146b49e6dba91742e639597a5b8"
REPS = {"Barcelona": ("1","2"), "Karolinska": ("1","2","3","4")}


def specification():
    """Recheck 766 role labels against all technical records, including the reserve header."""
    issued = receipt(safe(BASE, DESIGN), DESIGN_PIN)
    mapping = receipt(safe(REPO, MAPPING), MAPPING_PIN)
    require(issued["study"] == 766 and mapping["issued"] == DESIGN_PIN
            and mapping["column_index"] == "zero-based", "Mixed design versions")
    root = (BASE / DESIGN).parent / "metadata"
    records = {key:receipt(safe(root,key),pin) for key,pin in issued["files"].items()}
    headers = {obj["url"]:obj for key,obj in records.items() if key.startswith("header")}
    samples = {s["sample"]:s for key,obj in records.items() if key.startswith("GSE")
               for s in obj["records"]}
    specs = {site:{} for site in REPS}
    for row in mapping["mapped"]:
        site, url, col = row["lab"], row["url"], row["column"]
        head = headers[url]
        require(url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
                and head["header"][col] == row["label"]
                and samples[row["sample"]].items() <= row.items(), "Incorrect sample mapping")
        meta = specs[site].setdefault(url, {
            "header":head["header"], "size":int(head["content_range"].split("/")[-1]),
            "modified":head["modified"], "slots":{},
        })
        slot = (("lower","higher").index(row["state"]),
                ("reference","polysome").index(row["fraction"]),
                REPS[site].index(row["replicate"]))
        require(slot not in meta["slots"] and col not in meta["slots"].values(), "Repeated sample")
        meta["slots"][slot] = col
    for site, inventory in specs.items():
        require(len(inventory) == 1 and len(next(iter(inventory.values()))["slots"]) == 4*len(REPS[site]),
                "Invalid axes")
    return specs


def member(site, payloads, *, exact_size):
    require(site in REPS, "Unknown study")
    [(url,meta)] = specification()[site].items()
    require(isinstance(payloads,dict) and set(payloads) == {url}, "Incorrect source")
    raw = payloads[url]
    if exact_size:
        require(isinstance(raw,bytes) and len(raw) == meta["size"], "Compressed size changed")
    table = unpack(raw)
    # Study 766 verified the first line. The serum reader also accepts comments,
    # so reject these before delegating TSV validation.
    require(not table.removeprefix(b"\xef\xbb\xbf").startswith(b"#"), "Expected first-line header")
    return url, meta, table


def annotation(site, label):
    """Preserve the complete decoded label and the original identifier without remapping."""
    fields = label.split(",") if site == "Barcelona" else [label]
    if len(fields) == 1:
        fields.extend(("",""))
    require(len(fields) == 3 and fields[0] and fields[0] == fields[0].strip(),
            "Invalid annotation")
    return (*fields, label)


def parse_site(site, payloads):
    """Keep author order. Numeric conversion is restricted to the assigned sample columns."""
    _, meta, table = member(site,payloads,exact_size=False)
    labels, observed = [], []
    for fields in rows(table,meta["header"]):
        labels.append(annotation(site,fields[0]))
        observed.append([number(fields[k],site=="Karolinska") for k in meta["slots"].values()])
    require(labels and len({label[-1] for label in labels}) == len(labels),
            "Empty or repeated raw labels")
    values = np.empty((len(labels),2,2,len(REPS[site])),dtype=np.float64)
    for slot,column in zip(meta["slots"],np.asarray(observed).T,strict=True):
        values[(slice(None),*slot)] = column
    names = ("gene_id","gene_name","gene_type","raw_label")
    return {"values":values, **{k:np.asarray(v) for k,v in zip(names,zip(*labels),strict=True)}}


def authenticate(site, payloads):
    """Validate acquisition size and header. Compute fresh whole-file digests."""
    url,meta,table = member(site,payloads,exact_size=True)
    require(next(rows(table,meta["header"]),None) is not None, "No body rows")
    return {url:{"size":meta["size"], "modified":meta["modified"],
                 "sha256":digest(payloads[url]), "decoded_sha256":digest(table)}}


def preflight(lock_path, pin):
    """Require a separate assessment lock and independently authenticate every named path."""
    lock = receipt(Path(lock_path),pin)
    require(isinstance(lock,dict) and {"sites","protocol","files","archives"} <= lock.keys()
            and lock["sites"] == list(REPS), "Wrong study")
    for group,root in (("files",REPO),("archives",BASE)):
        require(isinstance(lock[group],dict), "Invalid inventory")
        for key,expected in lock[group].items():
            with safe(root,key).open("rb") as stream:
                require(hashlib.file_digest(stream,"sha256").hexdigest() == expected,
                        "Locked file changed")
    files = lock["files"]
    require(files.get(MAPPING) == MAPPING_PIN and files.get(PLAN) == PLAN_PIN
            and files.get(SCRIPT) == digest(Path(__file__).read_bytes())
            and files.get(SHARED) == SHARED_PIN
            and lock["archives"].get(DESIGN) == DESIGN_PIN, "Reader inputs missing")
    require(any(key.startswith("docs/") and key.endswith("_plan.md")
                and key != PLAN and value == lock["protocol"] for key,value in files.items())
            and sum(key.startswith(("scripts/","src/vhcell/"))
                    and key.endswith(".py") and key not in (SCRIPT,SHARED) for key in files) >= 2,
            "Missing separate plan, prediction or scoring source")
    specification()
    return lock


def acquire(lock_path, pin, fetch):
    """A trusted caller must restrict fetch to authenticated HTTPS without redirects."""
    preflight(lock_path,pin)
    payloads, manifest = {}, {"lock":pin, "sites":{}}
    for site, inventory in specification().items():
        [(url,meta)] = inventory.items()
        with fetch(url) as response:
            headers = response.headers
            require(response.status == 200 and response.url == url
                    and "Content-Range" not in headers and "Location" not in headers
                    and headers.get_all("Content-Encoding",["identity"]) == ["identity"]
                    and headers.get_all("Content-Length") == [str(meta["size"])]
                    and headers.get_all("Last-Modified") == [meta["modified"]]
                    and len(headers.get_all("Content-Disposition",[])) <= 1
                    and headers.get_filename() in (None,url.split("/")[-1]),
                    "Unexpected source or transport metadata")
            raw = response.read(meta["size"]+1)
            require(len(raw) == meta["size"], "Incomplete or oversized object")
            payloads[site] = {url:raw}
        manifest["sites"][site] = authenticate(site,payloads[site])
    preflight(lock_path,pin)
    return payloads, manifest
