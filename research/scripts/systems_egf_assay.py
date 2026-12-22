"""Study 853. Offline technical reader and separated array folds. No acquisition."""
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import lcm
from pathlib import Path
import re
import zlib

import numpy as np

from scripts.systems_polymerase_controls import folds


BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
EARLY = BASE / "2026-12-19-systems-egf-eligibility/issued"
MAP = BASE / "2026-12-19-systems-egf-membership/issued"
REPO = Path(__file__).resolve().parents[1]
PLAN = "fe4570fda4092bc83eeeb6aae2a20d175643cda6990e6b2590973e8de0fb48ac"
PRIOR = "a72b94b229b8ee68a4e7d4fa7f07df28ad29e90d5bfe5a47ba80e54e46a9049f"
MEMBERSHIP = "c7d1eb7eae1cedb23c04270fad9cfd162d195d3080a0dd4769fa3927f975b4a9"
FOLDS = "bb28068434f9ce9b75b5204051c840102ebc596fc6213097138949dc6456d860"
PATTERN = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
SITES = ("Cleveland", "Maryland")
# Indices are local positions in increasing selected-column order.
BLOCKS = {"Cleveland": (((0, 1), (2, 3)),),
          "Maryland": (((1,), (0, 2)), ((3, 5), (4,)), ((6,), (7,)))}


@dataclass(frozen=True)
class Design:
    site: str
    series: str
    platform: str
    source: dict
    samples: list
    columns: list
    header: bytes
    tokens: list
    rows: np.ndarray
    genes: np.ndarray
    chrom: np.ndarray
    standard: np.ndarray


@dataclass(frozen=True)
class Assay:
    site: str
    genes: np.ndarray          # Coding atlas indices repeated once per probe
    chrom: np.ndarray
    standard: np.ndarray       # True only for probes on the standard common axis
    values: np.ndarray
    source: str | None = None  # Only the authenticated byte reader supplies this


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    require(digest(path) == expected, "Technical record digest")
    return path


def rows(folder, name, pins):
    with checked(folder / name, pins[name]).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def design():
    """Only public ID lists, technical labels and platform maps. No assay body paths."""
    old = json.loads(checked(EARLY / "issued.json", PRIOR).read_text())
    current = json.loads(checked(MAP / "issued.json", MEMBERSHIP).read_text())
    require(current["prior"] == PRIOR and current["axis"]["eligible"], "Wrong source")
    common = rows(MAP, "common.tsv", current["pins"])
    labels = {int(r["atlas_index"]): r["chromosome"] for r in common}
    standard = {int(r["atlas_index"]) for r in common if r["also_standard"] == "1"}
    require(len(labels) == len(common) == 16316 and len(standard) == 13873, "Unexpected axes")
    specs = {}
    for site in SITES:
        previous, record = old["sites"][site], current["sites"][site]
        selected = sorted(record["selected_columns"], key=record["selected_columns"].get)
        columns = [record["selected_columns"][s] for s in selected]
        require(selected == [record["samples"][k - 1] for k in columns] ==
                [r["gsm"] for r in previous["included"]], "Sample alignment")
        tokens = checked(MAP / (site + ".ids"), record["ids"]).read_bytes().splitlines()
        lookup = {token.strip(b'"').decode("ascii"): i for i, token in enumerate(tokens)}
        require(len(lookup) == len(tokens) == record["matrix_keys"], "Probe tokens")
        name = site + ".tsv"
        original = {r["probe"]: (int(r["atlas_index"]), r["standard"] == "1")
                    for r in rows(EARLY, name, old["pins"]) if r["common"] == "1"}
        mapped = rows(MAP, name, current["pins"])
        positions = np.array([lookup[r["probe"]] for r in mapped], dtype=np.int64)
        genes = np.array([int(r["atlas_index"]) for r in mapped], dtype=np.int64)
        keep = np.array([original[r["probe"]][1] and i in standard for i, r in zip(genes, mapped)])
        require(all(original[r["probe"]][0] == i for i, r in zip(genes, mapped)) and
                len(set(positions)) == len(genes) == current["probes"][site] and
                set(genes) == set(labels) and set(genes[keep]) == standard, "Probe mapping")
        specs[site] = Design(site, previous["series"], previous["platform"], record["source"],
                             record["samples"], columns, record["header"].encode(), tokens,
                             positions, genes, np.array([labels[i] for i in genes]), keep)
    return specs


def unquote(text):
    return text[1:-1] if text.startswith(b'"') and text.endswith(b'"') else text


def number(token):
    token = unquote(token)
    require(len(token) <= 64 and PATTERN.fullmatch(token), "Malformed required observation")
    value = float(token)
    require(np.isfinite(value) and (value or not re.search(rb"[1-9]", token.lower().split(b"e")[0])),
            "Out-of-range observation")
    return value


def _decode(body, spec):
    decoder = zlib.decompressobj(31)
    try:
        plain = decoder.decompress(body, 128 * 1024 ** 2)
    except zlib.error:
        raise ValueError("Invalid archive") from None
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "Incomplete or extra gzip")
    stream = BytesIO(plain)

    def line():
        raw = stream.readline(131073)
        require(0 < len(raw) <= 131072, "Missing or oversized row")
        return raw.removesuffix(b"\n").removesuffix(b"\r")

    expected = {b"!Series_geo_accession": [spec.series.encode()],
                b"!Sample_geo_accession": [s.encode() for s in spec.samples],
                b"!Sample_platform_id": [spec.platform.encode()] * len(spec.samples)}
    found = set()
    while (text := line()) != b"!series_matrix_table_begin":
        key, *parts = text.split(b"\t")
        require(not key or key.startswith((b"!Series_", b"!Sample_", b"!Platform_")), "Metadata record")
        if key in expected:
            require(key not in found and [unquote(x) for x in parts] == expected[key], "Metadata mismatch")
            found.add(key)
    require({b"!Series_geo_accession", b"!Sample_geo_accession"} <= found and line() == spec.header,
            "Missing metadata or changed header")
    selected = {row: i for i, row in enumerate(spec.rows)}
    values = np.full((len(spec.rows), len(spec.columns)), np.nan)
    for row, token in enumerate(spec.tokens):
        text = line()
        require(text.startswith(token + b"\t") and text.count(b"\t") == len(spec.samples), "Probe order or width")
        if row in selected:
            fields = text.split(b"\t")
            values[selected[row]] = [number(fields[column]) for column in spec.columns]
    require(line() == b"!series_matrix_table_end" and not stream.read().strip(b"\r\n")
            and np.isfinite(values).all(), "Incomplete table")
    return Assay(spec.site, spec.genes, spec.chrom, spec.standard, values, spec.source["sha256"])


def read(bodies):
    """For future authorized, independently registered acquisition. No network or disk writes."""
    specs = design()
    require(set(bodies) == set(SITES), "Expected both sites")
    for site, body in bodies.items():
        pin = specs[site].source
        require(type(body) is bytes and len(body) == pin["size"] and sha256(body).hexdigest() == pin["sha256"],
                "Unexpected compressed source")
    return {site: _decode(bodies[site], specs[site]) for site in SITES}


def panels(site):
    blocks = BLOCKS[site]
    choices = {"main": blocks, "standard": blocks}
    if site == "Maryland":
        choices["matched"] = (((1,), (2,)), ((3,), (4,)), ((6,), (7,)))
        for j in range(len(blocks)):
            choices[f"omit_date_{j}"] = blocks[:j] + blocks[j + 1:]
    for sample in sorted(i for block in blocks for arm in block if len(arm) > 1 for i in arm):
        choices[f"omit_sample_{sample}"] = tuple(
            tuple(tuple(i for i in arm if i != sample) for arm in block) for block in blocks)
    return choices


def percentiles(values, genes, reference):
    """Each training gene contributes exactly one unit, regardless of probe multiplicity."""
    require(np.isfinite(values).all(), "Nonfinite input")
    _, inverse, counts = np.unique(genes[reference], return_inverse=True, return_counts=True)
    scale = lcm(*map(int, np.unique(counts)))
    mass = len(counts) * scale
    require(0 < 2 * mass <= np.iinfo(np.int64).max, "Reference weight range")
    weights = scale // counts[inverse]
    observed = values[reference]
    order = observed.argsort()
    ordered = observed[order]
    cumulative = np.r_[np.int64(0), weights[order].cumsum()]
    left = cumulative[np.searchsorted(ordered, values, side="left")]
    right = cumulative[np.searchsorted(ordered, values, side="right")]
    return (left + right) / (2 * mass)


def split(assay, panel, train, test):
    """Recreate labels on any nested partition without using outside probes for scaling."""
    choices = panels(assay.site)
    require(panel in choices, "Unknown panel")
    train, test = np.asarray(train), np.asarray(test)
    for indices in (train, test):
        require(indices.ndim == 1 and indices.dtype.kind in "iu" and len(indices)
                and (indices[1:] > indices[:-1]).all(), "Expected distinct sorted integers")
    query = np.concatenate((train, test))
    require(len(np.unique(query)) == len(query), "Train/test overlap")
    mask = np.isin(assay.genes, query)
    if panel == "standard":
        mask &= assay.standard
    genes = assay.genes[mask]
    axis, counts = np.unique(genes, return_counts=True)
    require(len(axis) == len(query), "Outside panel")
    reference = np.isin(genes, train)
    # First and last middle positions coincide when the probe count is odd.
    offsets = np.cumsum(counts) - counts
    low, high = offsets + (counts - 1) // 2, offsets + counts // 2

    def mean(indices):
        estimates = []
        for sample in indices:
            p = percentiles(assay.values[mask, sample], genes, reference)
            ordered = p[np.lexsort((p, genes))]
            estimates.append((ordered[low] + ordered[high]) / 2)
        return np.mean(estimates, axis=0)

    y = np.mean([mean(egf) - mean(control) for control, egf in choices[panel]], axis=0)
    require(np.isfinite(y).all() and (np.abs(y) <= 1).all(), "Invalid percentile contrast")
    train, test = train.astype(np.int64), test.astype(np.int64)
    return (dict(train=train, y=y[np.searchsorted(axis, train)], test=test),
            dict(test=test, y=y[np.searchsorted(axis, test)]))


def stamp():
    paths = ("scripts/systems_egf_assay.py", "tests/test_systems_egf_assay.py",
             "scripts/systems_polymerase_controls.py")
    checked(REPO / paths[-1], FOLDS)
    checked(REPO / "docs/repeat_systems_egf_assay_plan.md", PLAN)
    return {key: digest(REPO / key) for key in paths}


def _axes(a):
    n = len(a.genes)
    expected_columns = 4 if a.site == "Cleveland" else 8
    require(n and a.genes.shape == a.chrom.shape == a.standard.shape == (n,) and a.genes.dtype.kind in "iu"
            and np.all(a.genes < 19301) and np.all(a.genes >= 0) and a.standard.dtype == bool
            and a.values.shape == (n, expected_columns) and a.values.dtype == np.float64
            and np.isfinite(a.values).all(), "Malformed assay")
    genes, first, inverse = np.unique(a.genes, return_index=True, return_inverse=True)
    require(np.array_equal(a.chrom[first][inverse], a.chrom), "Conflicting gene chromosome")
    groups = folds(a.chrom[first])
    require(set(groups) == set(range(4)) and
            set(groups[np.isin(genes, a.genes[a.standard])]) == set(range(4)), "Missing fold")
    return genes, a.chrom[first], groups, np.isin(genes, a.genes[a.standard])


def issue(assays, dest):
    """Create one private archive. The caller must isolate each visible packet separately."""
    dest = Path(dest)
    require(set(assays) == set(SITES) and all(assays[s].site == s for s in SITES), "Wrong site pair")
    synthetic = all(a.source is None for a in assays.values())
    if not synthetic:
        for site, spec in design().items():
            a = assays[site]
            require(a.source == spec.source["sha256"] and np.array_equal(a.genes, spec.genes)
                    and np.array_equal(a.chrom, spec.chrom) and np.array_equal(a.standard, spec.standard),
                    "Mixed or changed sources")
    axes = [_axes(assays[s]) for s in SITES]
    require(all(np.array_equal(left, right) for left, right in zip(*axes)), "Different site axes")
    genes, _, groups, standard = axes[0]
    receipt = dict(study=853, plan=PLAN, code=stamp(), membership=MEMBERSHIP, synthetic=synthetic,
                   measurements_authorized=False, visible={}, truth={})
    dest.mkdir(mode=0o700, exist_ok=False)
    for site, a in assays.items():
        for panel in panels(site):
            active = standard if panel == "standard" else np.ones(len(genes), bool)
            for k in range(4):
                train, test = genes[active & (groups != k)], genes[active & (groups == k)]
                packets = split(a, panel, train, test)
                name = f"{site}/{panel}/fold{k}.npz"
                for role, packet in zip(("visible", "truth"), packets):
                    path = dest / role / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        np.savez(stream, **packet)
                    receipt[role][name] = digest(path)
    with (dest / "issued.json").open("x") as stream:
        print(json.dumps(receipt, indent=2, sort_keys=True), file=stream)
    return receipt


def rehearse(dest):
    """Full technical axes and seeded synthetic ties. No assay bodies or acquisition."""
    generator = np.random.default_rng(853)
    pair = {}
    for site, spec in design().items():
        shape = (len(spec.genes), 4 if site == "Cleveland" else 8)
        fake = generator.integers(-32, 33, size=shape).astype(np.float64)
        pair[site] = Assay(site, spec.genes, spec.chrom, spec.standard, fake)
    return issue(pair, dest)
