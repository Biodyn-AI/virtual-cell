"""Study 752. Read the locked 751 design, with no network client or disk writes."""
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
import zlib

import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
DESIGN = "2026-12-18-systems-serum-design/issued.json"
DESIGN_PIN = "5e1187eb69d8063afdb94f419c3c1abb4c6ad2eee7c195dcd4d317639146e927"
MAPPING = "results/systems_serum_design_mapping.json"
MAPPING_PIN = "a881010a49d5a1c22d1e15590547e9df43dec00259c2dfdcecd848021b2766a9"
PLAN = "docs/repeat_systems_serum_reader_plan.md"
PLAN_PIN = "7c305b8766a8e9353c52af15f73b6acb472df0ab8e00914668e144d6b9f97a91"
SCRIPT = "scripts/systems_serum_reader.py"
REPS = {"Trento": ("1", "2"), "Karolinska": ("1B", "2", "3", "4")}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def safe(root, key):
    parts = Path(key)
    path = root / key
    require(key and not parts.is_absolute() and ".." not in parts.parts
            and parts.as_posix() == key and path.resolve() == path and path.is_file(),
            "Invalid inventory path")
    return path


def receipt(path, pin):
    def unique(items):
        require(len(items) == len(dict(items)), "Duplicate JSON key")
        return dict(items)

    require(path.is_file() and path.resolve() == path, "Expected absolute receipt path")
    raw = path.read_bytes()
    require(digest(raw) == pin, "Receipt digest mismatch")
    return json.loads(raw, object_pairs_hook=unique)


def specification():
    """Link the checked zero-based column mapping to exact 751 header snapshots."""
    issued = receipt(safe(BASE, DESIGN), DESIGN_PIN)
    mapping = receipt(safe(REPO, MAPPING), MAPPING_PIN)
    require(issued["study"] == 751 and mapping["issued"] == DESIGN_PIN
            and mapping["column_index"] == "zero-based", "Mixed design versions")
    root = (BASE / DESIGN).parent / "metadata"
    records = {key:receipt(safe(root, key), pin) for key, pin in issued["files"].items()}
    headers = {obj["url"]:obj for key, obj in records.items() if key.startswith("header")}
    samples = {row["sample"]:row for key, obj in records.items()
               if key.startswith("GSE") for row in obj["records"]}
    specs = {site:{} for site in REPS}
    for row in mapping["mapped"]:
        site, url, col = row["lab"], row["url"], row["column"]
        head = headers[url]
        require(url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/")
                and head["header"][col] == row["label"]
                and samples[row["sample"]].items() <= row.items(), "Incorrect sample mapping")
        # Range length is just the header preview. Its denominator is the full object size.
        meta = specs[site].setdefault(url, {
            "header":head["header"], "size":int(head["content_range"].split("/")[-1]),
            "modified":head["modified"], "slots":{},
        })
        slot = (("lower","higher").index(row["state"]),
                ("reference","polysome").index(row["fraction"]),
                REPS[site].index(row["replicate"]))
        require(slot not in meta["slots"] and col not in meta["slots"].values(),
                "Repeated column")
        meta["slots"][slot] = col
    for site, inventory in specs.items():
        slots = [slot for meta in inventory.values() for slot in meta["slots"]]
        require(len(inventory) == (1 if site == "Trento" else 16)
                and len(set(slots)) == len(slots) == 4*len(REPS[site]), "Invalid axes")
    return specs


def unpack(raw):
    """Bound expansion and reject concatenation, trailing bytes, bad CRC or truncation."""
    require(isinstance(raw, bytes) and len(raw) <= 16 << 20, "Invalid compressed body")
    decoder = zlib.decompressobj(wbits=31)
    try:
        table = decoder.decompress(raw, (256 << 20)+1)
    except zlib.error:
        raise ValueError("Invalid gzip member") from None
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
            and len(table) <= 256 << 20, "Expected one complete gzip member")
    return table


def rows(table, header):
    """Read one TSV line at a time without treating blank fields as missing values."""
    lines = io.TextIOWrapper(io.BytesIO(table), encoding="utf-8-sig", newline="")
    try:
        for index, line in enumerate(lines):
            require(index <= 7, "Too many prefix lines")
            if not line.startswith("#"):
                break
        else:
            raise ValueError("Missing header")
        require(next(csv.reader([line], delimiter="\t", strict=True)) == header,
                "Unexpected column labels")
        for line in lines:
            require("\x00" not in line and line.count("\t") == len(header)-1,
                    "Unexpected NUL or field boundary")
            fields = next(csv.reader([line], delimiter="\t", strict=True))
            require(len(fields) == len(header), "Wrong column count")
            yield fields
    except (UnicodeError, csv.Error):
        raise ValueError("Invalid UTF-8 TSV") from None


def number(text, counts):
    require(len(text) <= 64 and NUMBER.fullmatch(text), "Bad numeric syntax")
    value = float(text)
    require(0 <= value < float("inf"), "Invalid magnitude")
    # Reject underflow to a false zero and hidden fractions rounded to whole counts.
    if counts or value == 0:
        try:
            require(value.is_integer() and value < 2**53 and Decimal(text) == int(value),
                    "Inexact zero or count")
        except InvalidOperation:
            raise ValueError("Invalid exponent") from None
    return value


def members(site, payloads, *, exact_size):
    require(site in REPS, "Unknown study")
    inventory = specification()[site]
    require(set(payloads) == inventory.keys(), "Incomplete or unexpected source URLs")
    seen = set()
    for url, meta in inventory.items():
        raw = payloads[url]
        if exact_size:
            require(len(raw) == meta["size"], "Compressed size changed")
        table = unpack(raw)
        decoded = digest(table)
        require(decoded not in seen, "Repeated table")
        seen.add(decoded)
        yield url, meta, table, decoded


def parse_site(site, payloads):
    """Parse checked URLs, headers and rows. For live provenance first use acquire."""
    counts = site == "Karolinska"
    for index, (_, meta, table, _) in enumerate(members(site, payloads, exact_size=False)):
        # Comparing all ordered annotation fields detects both reordering and subtle
        # changes in feature definitions without holding 16 copies of the roster.
        annotations = hashlib.sha256()
        columns = list(meta["slots"].values())
        observed = []
        if not index:
            ids, names, chromosomes = [], [], []
        for fields in rows(table, meta["header"]):
            if counts:
                annotations.update(("\t".join(fields[:7]) + "\n").encode())
            if not index:
                identity = fields[0 if counts else 2]
                require(identity and identity == identity.strip(), "Missing or ambiguous gene ID")
                ids.append(identity)
                names.append(fields[6 if counts else 0])
                chromosomes.append(fields[1])
            observed.append([number(fields[j], counts) for j in columns])
        if not index:
            require(ids and len(ids) == len(set(ids)), "Empty or repeated gene IDs")
            expected = annotations.digest()
            values = np.empty((len(ids), 2, 2, len(REPS[site])), dtype=np.float64)
        require(len(observed) == len(ids) and annotations.digest() == expected,
                "Different annotation or row order")
        for slot, column in zip(meta["slots"], np.asarray(observed).T, strict=True):
            values[(slice(None), *slot)] = column
    return {"gene_id":np.asarray(ids), "gene_name":np.asarray(names),
            "chromosome":np.asarray(chromosomes), "values":values}


def authenticate(site, payloads):
    """Validate published source metadata and fingerprint whole objects for later replay."""
    manifest = {}
    for url, meta, table, decoded in members(site, payloads, exact_size=True):
        require(next(rows(table, meta["header"]), None) is not None, "No body rows")
        manifest[url] = {"size":meta["size"], "modified":meta["modified"],
                         "sha256":digest(payloads[url]), "decoded_sha256":decoded}
    return manifest


def preflight(lock_path, pin):
    """Check all declared artifacts before any callback. Extra metadata is allowed."""
    lock = receipt(Path(lock_path), pin)
    require(isinstance(lock, dict) and {"sites","protocol","files","archives"} <= lock.keys()
            and lock["sites"] == list(REPS), "Wrong study")
    for group, root in (("files", REPO), ("archives", BASE)):
        require(isinstance(lock[group], dict), "Invalid inventory")
        for key, expected in lock[group].items():
            with safe(root, key).open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                        "Locked file changed")
    files = lock["files"]
    require(files.get(MAPPING) == MAPPING_PIN and files.get(PLAN) == PLAN_PIN
            and files.get(SCRIPT) == digest(Path(__file__).read_bytes())
            and lock["archives"].get(DESIGN) == DESIGN_PIN, "Reader inputs missing")
    require(any(key.startswith("docs/") and key.endswith("_plan.md")
                and key != PLAN and value == lock["protocol"] for key,value in files.items())
            and sum(key.startswith(("scripts/","src/vhcell/"))
                    and key.endswith(".py") and key != SCRIPT for key in files) >= 2,
            "Missing separate plan, prediction or scoring source")
    specification()
    return lock


def acquire(lock_path, pin, fetch):
    """Run only under later authorization. Caller supplies a trusted, no-redirect fetch."""
    preflight(lock_path, pin)
    payloads, manifest = {}, {"lock":pin, "sites":{}}
    for site, inventory in specification().items():
        payloads[site] = {}
        for url, meta in inventory.items():
            with fetch(url) as response:
                headers = response.headers
                require(response.status == 200 and response.url == url
                        and "Content-Range" not in headers and "Location" not in headers
                        and headers.get_all("Content-Encoding", ["identity"]) == ["identity"]
                        and headers.get_all("Content-Length") == [str(meta["size"])]
                        and headers.get_all("Last-Modified") == [meta["modified"]]
                        and len(headers.get_all("Content-Disposition", [])) <= 1
                        and headers.get_filename() in (None, url.split("/")[-1]),
                        "Unexpected source or transport metadata")
                raw = response.read(meta["size"]+1)
                require(len(raw) == meta["size"], "Incomplete or oversized object")
                payloads[site][url] = raw
        manifest["sites"][site] = authenticate(site, payloads[site])
    preflight(lock_path, pin)
    return payloads, manifest
