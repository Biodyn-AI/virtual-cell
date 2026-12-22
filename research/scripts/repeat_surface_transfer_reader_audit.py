"""Verify sealed Oxford and Cambridge ADT panels directly from the two H5AD archives."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

# Independent fingerprint of the complete antibody order in each source's feature list.
# The 27 one-based antibody positions agree despite the different deposited aliases.
PANELS = {
    "Oxford": "76796a7975bfdd3daf20a1a48d96b438204fdb02ddd109fd9330138db589a08d",
    "Cambridge": "74efb018dac4f57fa9e91f875bbb85198eb1bdd26d363225db098a39e4fb225c",
}
ARCHIVES = {"Oxford": "oxford.h5ad", "Cambridge": "haniffa.h5ad"}
MARKERS = ("CD3 CD20 CD25 CD27 CD45RO CD69 CD57 CD127 TIGIT CD226 CD279 CD103 CD107a "
           "CD155 CD275 CD154 ICOS CCR6 CXCR5 CD1c CD4 CD8 CD14 CD19 CD56 CD45RA HLA-DR").split()
POSITIONS = [17,46,38,70,39,63,81,133,41,121,40,62,71,9,5,15,84,60,61,74,34,18,36,20,19,29,73]
BLOCK = 2_000_000


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def strings(frame, key):
    entries = frame[key][:]
    categories = frame.get("__categories")
    if categories is None or key not in categories:
        return entries.astype(str)
    labels = categories[key][:].astype(str)
    if entries.min() < -1 or entries.max() >= len(labels):
        raise ValueError(f"Unknown category for {key}")
    # The last slot represents missing observations encoded as -1.
    return np.append(labels.astype(object), "")[entries]


def feature_slots(var, site):
    names = var["_index"][:].astype(str)
    antibodies = np.flatnonzero(strings(var, "feature_types") == "Antibody Capture")
    ordered = names[antibodies].tolist()
    if len(set(ordered)) != 192 or digest("\n".join(ordered)) != PANELS[site]:
        raise ValueError(f"{site} antibody order or identity changed")
    chosen = antibodies[np.array(POSITIONS)-1]
    slots = np.full(len(names), -1, dtype=np.int16)
    slots[chosen] = np.arange(len(MARKERS))
    return slots, dict(zip(MARKERS, names[chosen].tolist(), strict=True))


def cohort(obs, site):
    if site == "Oxford":
        rows = np.flatnonzero(strings(obs,"Institute") == site)
        people, samples, pools = (strings(obs, key)[rows]
                                  for key in ("COMBAT_ID","scRNASeq_sample_ID","Pool_ID"))
    else:
        initial = (strings(obs,"Site") == site) & (strings(obs,"Resample") == "Initial")
        lps = strings(obs, "time_after_LPS")
        rows = np.flatnonzero(initial & ((lps == "") | (lps == "nan")))
        people, samples = (strings(obs,key)[rows] for key in ("patient_id","sample_id"))
        pools = np.array([s.partition("_")[0] for s in samples])
    if not len(rows) or "" in people or "" in samples:
        raise ValueError(f"Missing {site} participant or specimen")
    barcodes = obs[obs.attrs["_index"]][:][rows].astype(str)
    return rows, people, samples, pools, barcodes


def read_counts(raw, rows, slots):
    """Scan nonzero offsets in bounded blocks and map them back to cells by pointer search."""
    n, features = raw.attrs["shape"]
    ptr = raw["indptr"][:].astype(np.int64)
    if (len(slots) != features or len(ptr) != n+1 or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
            or ptr[-1] != len(raw["indices"]) or ptr[-1] != len(raw["data"])):
        raise ValueError("Invalid CSR shape or row pointers")
    local = np.full(n, -1, dtype=np.int32)
    local[rows] = np.arange(len(rows))
    result = np.zeros((len(rows), len(MARKERS)), dtype=np.int64)
    for start in range(0, ptr[-1], BLOCK):
        end = min(start+BLOCK, ptr[-1])
        first, last = np.searchsorted(ptr[1:], [start,end-1], side="right")
        if local[first:last+1].max() < 0:
            continue
        indices = raw["indices"][start:end]
        if indices.min() < 0 or indices.max() >= features:
            raise ValueError("Feature outside matrix")
        entries = np.flatnonzero(slots[indices] >= 0)
        # Restrict pointer searches to the current block. Empty rows have repeated ends.
        cell = first + np.searchsorted(ptr[first+1:last+2], start+entries, side="right")
        keep = local[cell] >= 0
        if not keep.any():
            continue
        selected = entries[keep]
        values = raw["data"][start:end][selected]
        if (not np.isfinite(values).all() or values.min() < 0
                or not np.array_equal(values, values.astype(np.int64))):
            raise ValueError("Expected integer raw antibody counts")
        np.add.at(result, (local[cell[keep]], slots[indices[selected]]), values.astype(np.int64))
    return result


def select(people, samples, counts):
    """Rank specimens within each participant using visible markers alone."""
    order = np.argsort(samples, kind="stable")
    boundaries = np.flatnonzero(samples[order[1:]] != samples[order[:-1]])+1
    valid = counts[:,:20].any(1)
    winners = {}
    for rows in np.split(order, boundaries):
        person, specimen = people[rows[0]], samples[rows[0]]
        if np.any(people[rows] != person):
            raise ValueError("Multiple participants for a specimen")
        eligible = rows[valid[rows]]
        rank = (-len(eligible), specimen)
        if len(eligible) >= 896 and (person not in winners or rank < winners[person][0]):
            winners[person] = rank, rows, eligible
    return winners


def audit_site(root, site):
    path = root/"sources"/ARCHIVES[site]
    expected = json.loads((root/f"{site}.json").read_bytes())
    with path.open("rb") as stream:
        archive = hashlib.file_digest(stream, "sha256").hexdigest()
    if archive != expected["archive_sha256"]:
        raise ValueError(f"{site} archive hash mismatch")
    with h5py.File(path, "r") as source:
        slots, mapping = feature_slots(source["var"], site)
        rows, people, samples, pools, ids = cohort(source["obs"], site)
        counts = read_counts(source["layers/raw"], rows, slots)
    selection = select(people, samples, counts)
    initial = len(set(people))
    metadata = dict(site=site, archive_sha256=archive, mapping=mapping, initial=initial,
                    excluded=initial-len(selection), donors={})
    checked = {}
    for person, ((_, specimen), group, eligible) in sorted(selection.items()):
        key = site+"-"+digest(site+"/"+person)[:16]
        if key in checked or len(np.unique(ids[group])) != len(group):
            raise ValueError(f"Repeated participant token or barcode in {key}")
        prefix = "/".join(("surface-v1", site, person, specimen, ""))
        hashes = [digest(prefix+code) for code in ids[eligible]]
        chosen = eligible[np.argsort(hashes)[:896]]
        ref, query = chosen[:128], chosen[128:]
        if len(set(pools[chosen])) != 1:
            raise ValueError(f"Ambiguous pool for {key}")
        donor = dict(sample_sha256=digest(specimen), pool=str(pools[chosen[0]]), count=len(group))
        metadata["donors"][key] = donor
        file = key+".npz"
        with np.load(root/"calibration"/file) as inputs, np.load(root/"outcomes"/file) as truth:
            for block, field, rebuilt in (
                (inputs, "reference_ids", ids[ref]), (inputs, "ids", ids[query]),
                (truth, "ids", ids[query]), (inputs, "x", counts[ref,:20]),
                (inputs, "y", counts[ref,20:]), (inputs, "query", counts[query,:20]),
                (truth, "y", counts[query,20:]),
            ):
                if not np.array_equal(block[field], rebuilt):
                    raise AssertionError(f"{key} mismatch in {block.zip.filename}, {field}")
        checked[key] = dict(**donor, eligible_cells=len(eligible),
                            cell_order_sha256=digest("\n".join(ids[chosen])),
                            counts_sha256=hashlib.sha256(counts[chosen].astype("<i8").tobytes()).hexdigest())
    if metadata != expected:
        raise ValueError(f"Inconsistent {site} participant or feature metadata")
    for folder in ("calibration","outcomes"):
        if {p.stem for p in (root/folder).glob(site+"-*.npz")} != set(checked):
            raise ValueError(f"{site} {folder} inventory differs")
    n = len(checked)
    return dict(archive_sha256=archive, antibody_sha256=PANELS[site], mapping=mapping,
                participants=n, initially_available=initial, specimens=len(set(samples)),
                reference_counts=n*128*27, query_input_counts=n*768*20,
                query_target_counts=n*768*7, donors=checked)


def audit(root):
    receipt = json.loads((root/"issued.json").read_bytes())
    manifest = (root/"issued.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != receipt["release"]:
        raise ValueError("Issued forecast manifest mismatch")
    for site in ARCHIVES:
        names = set(json.loads((root/f"{site}.json").read_bytes())["donors"])
        if not names or names != {p.stem for p in (root/"outcomes").glob(site+"-*.npz")}:
            raise ValueError("Wait for both cohorts' scored outcome arrays")
    studies = {}
    for site in ARCHIVES:
        studies[site] = audit_site(root, site)
        print("Verified", site, studies[site]["participants"], "participants", flush=True)
    return dict(issued=receipt["release"], sites=studies)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = audit(args.root)
    if args.output.exists():
        np.testing.assert_equal(report, json.loads(args.output.read_bytes()))
    else:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
