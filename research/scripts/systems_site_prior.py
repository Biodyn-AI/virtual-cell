"""Study 673. Extract one HEK293F time course on the fixed human site graph."""
import argparse
import csv
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from subprocess import check_output
from zipfile import ZipFile
import zlib

import numpy as np


STUDY = "This study (HEK293F TR)"
MINUTES = (1, 2, 3, 5, 7, 9, 12, 15)
MEMBER = "phosphonetworks/data/intermediate_files/preprocessed_egf_data.csv.gz"
ROSTER = ("accession", "residue", "position", "substrate_gene")
GRAPH_SHA = "49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1"
INVENTORY_SHA = "9cf9d0a73c9279afbce5ecacb5b64dd9a421aa2947ee23c1c3e2ca63352c2cf4"
PLAN_SHA = "f87bb870fd42fce167a2d89fda69db5c3774e11ef9b4e8ab8dc0604ace4f68d0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_member(read, size, expected):
    """Fetch exact ZIP directory and one allowed entry. Avoid reading adjacent data."""
    trailer = read(size-22, 22)
    marker, disk, first, n, total, length, offset, comment = struct.unpack("<4s4H2LH", trailer)
    if (marker != b"PK\5\6" or disk or first or n != total or comment or length > 2**20
            or offset + length != size-22):
        raise ValueError("ZIP inventory layout")
    # ZipFile reports offsets relative to this in-memory fragment.
    with ZipFile(BytesIO(read(offset, length) + trailer)) as z:
        listing = [dict(name=i.filename, bytes=i.file_size, compressed=i.compress_size)
                   for i in z.infolist()]
        if listing != expected or z.namelist().count(MEMBER) != 1:
            raise ValueError("Changed ZIP inventory")
        entry = z.getinfo(MEMBER)
        local = offset + entry.header_offset
    head = read(local, 30)
    chars, extra = struct.unpack_from("<HH", head, 26)
    start = local + 30 + chars + extra
    packed = entry.compress_size
    if (head[:4] != b"PK\3\4" or struct.unpack_from("<H", head, 8)[0] != 8
            or start+packed > offset or chars != len(MEMBER)
            or read(local+30, chars) != MEMBER.encode()):
        raise ValueError("Local member header")
    step = 4 * 1024**2
    decoder = zlib.decompressobj(-15)
    payload = bytearray()
    for i in range(0, packed, step):
        payload.extend(decoder.decompress(read(start+i, min(packed-i, step))))
    if (not decoder.eof or decoder.unused_data or len(payload) != entry.file_size
            or zlib.crc32(payload) != entry.CRC):
        raise ValueError("Member integrity check failed")
    return payload


def retrieve(inventory, target):
    if digest(inventory) != INVENTORY_SHA:
        raise ValueError("Unverified 669 inventory")
    meta = json.loads(inventory.read_text())

    def read(offset, length):
        end = offset + length - 1
        raw = check_output(["curl", "-fsS", "-i", "--retry", "3", "--max-time", "100",
                            "--max-filesize", str(length), "--range", f"{offset}-{end}",
                            meta["url"]])
        headers = raw[:-length].lower().splitlines()
        expected = f"content-range: bytes {offset}-{end}/{meta['bytes']}".encode()
        if expected not in headers or not any(b" 206 " in line for line in headers):
            raise ValueError("Unverified range")
        return raw[-length:]

    content = extract_member(read, meta["bytes"], meta["files"])
    with target.open("xb") as f:
        f.write(content)


def project(stream, axis):
    # Literal identity lookup simultaneously enforces exact identity and canonical placement.
    index = {f"{a}_{r}{p}": i for i, (a, r, p) in enumerate(
        zip(axis["accession"], axis["residue"], axis["position"], strict=True))}
    if len(index) != len(axis["substrate_gene"]):
        raise ValueError("Ambiguous site axis")
    clock = {f"{m}min": t for t, m in enumerate(MINUTES)}
    values = np.full((len(MINUTES), len(index)), np.nan)
    seen = np.zeros_like(values, dtype=bool)
    rows = csv.reader(stream)
    header = next(rows)
    columns = ("study", "comparison", "id", "logFC")
    if any(header.count(k) != 1 for k in columns):
        raise ValueError("Unverified columns")
    study, comparison, identifier, effect = map(header.index, columns)
    excluded = 0
    for row in rows:
        if row[study] != STUDY:
            continue
        if row[comparison] not in clock:
            raise ValueError("Unexpected time")
        i = index.get(row[identifier])
        if i is None:
            excluded += 1
            continue
        t = clock[row[comparison]]
        if seen[t, i]:
            raise ValueError("Ambiguous time-site assignment")
        seen[t, i] = True
        text = row[effect].strip()
        if text.lower() not in ("", "na", "nan"):
            values[t, i] = float(text)
            if not np.isfinite(values[t, i]):
                raise ValueError("Nonfinite effect")
    valid = np.isfinite(values)
    any_time, complete = valid.any(axis=0), valid.all(axis=0)
    if not valid.any(axis=1).all():
        raise ValueError("A designated time has no mapped observations")
    stats = dict(rows=int(seen.sum()) + excluded, excluded_rows=excluded,
                 missing_mapped_rows=int((seen & ~valid).sum()), observed=int(valid.sum()),
                 sites=int(any_time.sum()), complete=int(complete.sum()),
                 partial=int((any_time & ~complete).sum()),
                 substrates=len(set(axis["substrate_gene"][any_time])),
                 residues={r: int((any_time & (axis["residue"] == r)).sum()) for r in "STY"},
                 by_minute=valid.sum(axis=1).tolist())
    return dict(**axis, minutes=np.array(MINUTES), log2fc=values, valid=valid, complete=complete), stats


def issue(folder, source):
    graph = folder.parent / "2026-12-18-systems-phosphosites" / "issued"
    if digest(graph / "issued.json") != GRAPH_SHA:
        raise ValueError("Incorrect graph receipt")
    files = json.loads((graph / "issued.json").read_text())["files"]
    for key in ("graph.npz", "evidence.tsv"):
        if digest(graph / key) != files[key]:
            raise ValueError("Incorrect input hash")
    with np.load(graph / "graph.npz", allow_pickle=False) as g:
        axis = {k: g[k] for k in ROSTER}
    with (graph / "evidence.tsv").open() as f:
        cites = sum("41741430" in re.findall(r"\d+", row["pmids"])
                    for row in csv.DictReader(f, delimiter="\t"))
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        arrays, coverage = project(stream, axis)
    out = folder / "issued"
    with (out / "prior.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    receipt = dict(study=673, arm=STUDY, source="10.5281/zenodo.18390833",
                   attribution="Garrido-Rodriguez et al., CC BY 4.0. Axis from 653, SIGNOR 4.0.",
                   member=MEMBER, gzip_sha256=digest(source), inventory=INVENTORY_SHA,
                   graph_receipt=GRAPH_SHA, graph=files["graph.npz"], pmid_41741430_statements=cites,
                   scale="limma treated minus untreated after vsn generalized base-2 log",
                   limitations="HEK suspension cells, uncertain final dose, abundance and TMT effects",
                   minutes=list(MINUTES), coverage=coverage, plan=PLAN_SHA, code=digest(Path(__file__)),
                   files={"prior.npz": digest(out / "prior.npz")})
    with (out / "issued.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=("retrieve", "issue"))
    args = parser.parse_args()
    if digest(args.folder / "plan.md") != PLAN_SHA:
        raise ValueError("Plan mismatch")
    member = args.folder / "private" / Path(MEMBER).name
    if args.action == "retrieve":
        retrieve(args.folder.parent / "2026-12-18-systems-site-extension" / "Zenodo.directory.json",
                 member)
    else:
        issue(args.folder, member)
