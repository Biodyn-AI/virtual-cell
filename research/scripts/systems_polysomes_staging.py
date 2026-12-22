"""Study 707. Blinded, local-only interface for the estradiol polysome assay."""
import argparse
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zlib

import numpy as np

from scripts import systems_polysomes_platform as assay
from scripts.systems_polysomes_platform import require


PLAN = "d4eef73b63227723ad5c96aace4d4af13756b15ec17de6bcde1466319efbad38"
PINS = {
    "702": "950a2556dabec5fda7726c9f3ed3e9d905aed4e7e9388da8ed5fb1aaa8357436",
    "702_code": "04d85ba19204e0d4e08bf86f22aecd55e38ef5f070a40cb19e0c9664bcf6a522",
    "705": "d556006903ef9e12b89328455e217a3fba67202c5e207c4a6fbe5384ce6fa1b6",
    "roster": "2260d839e6f7442c0e4213c971e3ba06a9f22c1db5d311c4d2cd289c1b2e88e9",
}
AXES = ("genes", "chromosome", "common", "trento", "brown")
MAX_BYTES = 128 * 1024**2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_maps(root, site):
    """Authenticate technical design and roster. No ancillary expression inputs."""
    root = Path(root)
    platform = root / "2026-12-18-systems-polysomes-platform"
    axis = root / "2026-12-18-systems-polysomes-roster" / "issued"
    for key, path in (("702", platform/"issued"/"issued.json"), ("702_code", Path(assay.__file__)),
                      ("705", axis/"issued.json"), ("roster", axis/"roster.npz")):
        require(sha(path) == PINS[key], "Parent drift at " + key)
    design = assay.load(platform, site)
    with np.load(axis/"roster.npz", allow_pickle=False) as f:
        roster = {k: f[k] for k in AXES}
    require(len(roster["genes"]) == 19301, "Unexpected coding axis")
    _axes(site, design, roster)
    return design, roster


def _axes(site, design, roster):
    genes = roster["genes"]
    require(design["site"] == site and np.array_equal(design["genes"], genes), "Wrong assay axis")
    require(roster["chromosome"].shape == genes.shape and all(
        roster[k].dtype == bool and roster[k].shape == genes.shape for k in AXES[2:]), "Invalid mask")
    require(np.array_equal(roster[site.lower()], design["count"] > 0) and
            np.array_equal(roster["common"], roster["trento"] & roster["brown"]), "Wrong technical map")


def identifiers(site):
    """Axes are replicate, condition (reference then E2), arm (total then poly)."""
    return np.array([[[row[key][arm] for arm in ("total", "poly")]
                      for key in ("features", "withheld")] for row in assay.assignments(site)])


def _records(site, meta):
    ids = identifiers(site)
    protocol = meta["sample_protocols"]
    platform, suffix = ("GPL6480", ".txt.gz") if site == "Trento" else ("GPL6244", ".CEL.gz")
    require(protocol["Sample_platform_id"] == [platform] and protocol["Sample_channel_count"] == ["1"],
            "Unexpected platform")
    entries = []
    for k, condition, arm in np.ndindex(ids.shape):
        gsm = str(ids[k, condition, arm])
        row = dict(gsm=gsm, replicate=k+1, condition=("reference", "E2")[condition],
                   arm=("total", "poly")[arm])
        require(meta["roster"].count(row) == 1, "Assignment conflict")
        address = f"ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{gsm}{suffix}"
        require(protocol["Sample_supplementary_file"].count("ftp://" + address) == 1, "Invalid source")
        entries.append(dict(**row, platform=platform, url="https://" + address))
    require(len(meta["roster"]) == len(entries), "Unexpected roster member")
    return entries


def specification(home):
    """Write an offline acquisition manifest from study 700 catalog records only."""
    home = Path(home)
    require(sha(home/"plan.md") == PLAN, "Plan drift")
    sites = {}
    for site, accession in assay.SITES.items():
        design, roster = load_maps(home.parent, site)
        path = home.parent/"2026-12-18-systems-polysomes-search"/(accession + ".json")
        require(sha(path) == assay.INPUTS[path.name], "Wrong study 700 catalog")
        sites[site] = dict(series=accession, catalog_sha256=sha(path),
                           files=_records(site, json.loads(path.read_text())),
                           roles=assay.assignments(site), mapped=int((design["count"] > 0).sum()),
                           common=int(roster["common"].sum()))
    receipt = dict(study=707, scope="specification only, no acquisition or authorization",
                   plan=PLAN, code=sha(Path(__file__)), parents=PINS, sites=sites)
    (home/"issued").mkdir()
    with (home/"issued"/"issued.json").open("x") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")


def _measure(raw, ids, design):
    """Decode each GSM in isolation, requiring the exact set for this role."""
    require(set(raw) == set(ids.ravel()), "Wrong GSMs for assignment")
    digests = np.empty(ids.shape, dtype="U64")
    plain = np.empty_like(digests)
    samples = {}
    mapped = design["count"] > 0
    for pos, gsm in np.ndenumerate(ids):
        blob = raw[gsm]
        require(isinstance(blob, bytes) and 0 < len(blob) <= MAX_BYTES, "Invalid compressed array")
        try:
            with gzip.GzipFile(fileobj=BytesIO(blob), mode="rb") as stream:
                payload = stream.read(MAX_BYTES + 1)
        except (OSError, EOFError, zlib.error) as error:
            raise ValueError("Invalid gzip array") from error
        require(0 < len(payload) <= MAX_BYTES, "Invalid array size")
        digests[pos] = hashlib.sha256(blob).hexdigest()
        plain[pos] = hashlib.sha256(payload).hexdigest()
        sample = assay.measure(design, payload)
        for key in ("level", "above"):
            require(np.array_equal(np.isfinite(sample[key]), mapped), "Incomplete technical panel")
        samples[gsm] = sample
    require(len(set(digests.ravel())) == len(set(plain.ravel())) == ids.size, "Duplicate file")
    return samples, digests, plain


def baseline(site, raw, design, roster):
    """Accept reference files only. Preserve their technical levels for private scoring."""
    _axes(site, design, roster)
    ids = identifiers(site)[:, 0]
    samples, raw_sha, plain_sha = _measure(raw, ids, design)
    x = [assay.feature_matrix(row, {k: samples[k] for k in row["features"].values()})
         for row in assay.assignments(site)]
    return dict(site=np.array(site), ids=ids, features=np.stack(x, axis=1),
                raw_sha256=raw_sha, payload_sha256=plain_sha, **{k: roster[k].copy() for k in AXES})


def finish(controls, exposed, design):
    """Score side only. Combine reference packet and E2 bytes in the original order."""
    site = str(controls["site"])
    _axes(site, design, controls)
    ids = identifiers(site)
    require(np.array_equal(controls["ids"], ids[:, 0]), "Wrong baseline order")
    samples, raw_sha, plain_sha = _measure(exposed, ids[:, 1], design)
    record = dict(controls, ids=ids)
    for key, values in (("raw_sha256", raw_sha), ("payload_sha256", plain_sha)):
        hashes = np.stack((controls[key], values), axis=1)
        require(len(set(hashes.ravel())) == ids.size, "Duplicate reference or exposure")
        record[key] = hashes
    assay_levels = np.array([[samples[k]["level"] for k in row] for row in ids[:, 1]])
    record["levels"] = np.stack((controls["features"][:, :, :2], assay_levels.transpose(2, 0, 1)), axis=2)
    record.update(centered_change(record["levels"], controls[site.lower()], center="platform"))
    return record


def stage(site, raw, design, roster):
    """Convenience for trusted orchestration only. The learner never sees this packet."""
    ids = identifiers(site)
    require(set(raw) == set(ids.ravel()), "Unexpected files")
    ref = baseline(site, {k: raw[k] for k in ids[:, 0].ravel()}, design, roster)
    return finish(ref, {k: raw[k] for k in ids[:, 1].ravel()}, design)


def centered_change(levels, train, *, center="training"):
    """Local axis. Reapply inside every inner split to its own allowed genes.

    Only the training subset defines the array offsets. The explicit omitted index
    avoids even a floating-point contribution from the baseline used for features.
    """
    z = np.asarray(levels, dtype=float)
    mask = np.asarray(train)
    require(z.ndim == 4 and z.shape[1] in (3, 4) and z.shape[2:] == (2, 2), "Wrong level axes")
    require(mask.dtype == bool and mask.shape == (len(z),), "Expected training membership")
    require(center in ("training", "platform"), "Unknown center")
    if center == "training":
        require(mask.any() and np.isfinite(z[mask]).all(), "Training center unavailable")
        z = z - np.median(z[mask], axis=0)
    change = []
    for k in range(z.shape[1]):
        keep = np.arange(z.shape[1]) != k
        change.append(z[:, keep, 1].mean(axis=1) - z[:, keep, 0].mean(axis=1))
    total, poly = np.stack(change, axis=1).transpose(2, 0, 1)
    return dict(total=total, poly=poly, y=poly-total)


def _split(packet, panel, held, allowed):
    require(panel in ("common", str(packet["site"]).lower()), "Wrong technical panel")
    axis = packet["chromosome"]
    panel_mask = packet[panel]
    groups = {held} if isinstance(held, str) else set(held)
    require(groups and groups <= set(axis[panel_mask]), "Unknown or empty held chromosome set")
    inside = np.isin(axis, list(groups))
    train = panel_mask & ~inside
    if allowed is not None:
        allowed = np.asarray(allowed)
        require(allowed.dtype == bool and allowed.shape == axis.shape, "Expected full-axis allowance")
        train &= allowed
    return np.flatnonzero(train), np.flatnonzero(panel_mask & inside)


def calibration(packet, panel, held, *, allowed=None):
    """Private split driver only. Outer training ingredients for nested recentering."""
    train, _ = _split(packet, panel, held, allowed)
    return dict(train_idx=train, levels=packet["levels"][train])


def fold(packet, panel, held, rotation, *, allowed=None, center="training"):
    """One predictive call. All indexing uses independent copies, including x_test."""
    train, test = _split(packet, panel, held, allowed)
    x = packet["features"]
    require(isinstance(rotation, (int, np.integer)) and not isinstance(rotation, bool)
            and 1 <= rotation <= x.shape[1], "Rotation must be a one-based index")
    if len(train):
        require("levels" in packet, "Conditional fitting requires permitted training levels")
        y = centered_change(packet["levels"][train], np.ones(len(train), bool), center=center)["y"]
    else:
        # A no-label call can run before any exposed array has been opened.
        require(center == "platform", "No genes to define a training center")
        y = np.empty((0, x.shape[1]))
    return dict(train_idx=train, test_idx=test, x_train=x[train], y_train=y,
                x_test=x[test, rotation-1])


def answers(packet, panel, held, *, allowed=None, center="training"):
    """Score side only. Use precisely the same calibration labels as fold()."""
    train, test = _split(packet, panel, held, allowed)
    keep = np.concatenate((train, test))
    labels = centered_change(packet["levels"][keep], np.arange(len(keep)) < len(train), center=center)
    return dict(test_idx=test, **{k: y[len(train):].copy() for k, y in labels.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    specification(parser.parse_args().folder)
