"""Study 858. Historical arrays only. No acquisition or access to prospective assay files."""
import csv
from dataclasses import dataclass
import gzip
import hashlib
from itertools import accumulate, combinations
import json
from math import lcm
from pathlib import Path
import sys

import numpy as np

from scripts import systems_egf_assay as assay
from scripts.systems_egf_assay import require


ROOT = assay.BASE / "2026-12-19-systems-egf-rank-folds"
ARCHIVE = assay.BASE.parent / "backups/2026-11-19T142151Z-rna-kinetics/assay-sources"
PLAN = "b103e90bdd7f5231ba25294726e5b42b2cb21c8adfc5e6c09f648aef8fc8bd73"
READER = "4799296bb8ca6851aaf1f1ffeb8536188b2d5d4442397836512d81fe0d45f38f"
ATLAS = "28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264"
REGISTRATION = {"egf": "1b4dec4873aeda1ce3206813c999dd0e7fe4c03d4c0380659760d9a910a9ec84",
                "late": "660b13cbe428762d78872034e7a1dbffafafb7e4944ea397d0aeece003e76f17"}
SERIES = ("GSE33538", "GSE53405", "GSE14987")
KEYS = tuple("0123") + tuple(a+b for a, b in combinations("0123", 2))


@dataclass
class Panel:
    genes: np.ndarray      # Sorted coding-atlas indices
    chrom: np.ndarray      # One chromosome per gene
    probes: np.ndarray     # Gene index for each retained probe, in physical row order
    values: np.ndarray     # Controls first, followed by EGF
    controls: int


def signals(stream, spec, mapping):
    """Reuse the original titles and assay arms. Parse numbers only on the assigned rows and columns."""
    fields = {b"!Series_geo_accession", b"!Sample_title", b"!Sample_geo_accession", b"!Sample_platform_id"}
    if spec["series"] == "GSE14987":
        fields |= {b"!Sample_treatment_protocol_ch1", b"!Sample_data_processing"}
    metadata = {}
    for line in stream:
        if line.strip() == b"!series_matrix_table_begin":
            break
        key = line.partition(b"\t")[0]
        if key in fields:
            require(key not in metadata, "Duplicate metadata")
            metadata[key] = next(csv.reader([line.decode()], delimiter="\t"))[1:]
    require(metadata.keys() == fields and metadata[b"!Series_geo_accession"] == [spec["series"]], "Series conflict")
    labels = metadata[b"!Sample_geo_accession"]
    header = next(csv.reader([stream.readline().decode()], delimiter="\t"))
    require(header == ["ID_REF", *labels] and len(set(labels)) == len(labels) and
            all(len(values) == len(labels) for key, values in metadata.items() if key.startswith(b"!Sample_")),
            "Sample order or width")
    columns = [labels.index(sample) for sample in spec["samples"]]
    require([metadata[b"!Sample_title"][j] for j in columns] == spec["titles"] and
            all(metadata[b"!Sample_platform_id"][j] == spec["platform"] for j in columns), "Wrong arm or platform")
    if spec["series"] == "GSE14987":
        require(all("50 ng/ml for 2 hours" in metadata[b"!Sample_treatment_protocol_ch1"][j] and
                    "MAS5" in metadata[b"!Sample_data_processing"][j] for j in columns), "Wolfer protocol")
    probes = np.empty(len(mapping), dtype=np.int64)
    values = np.empty((len(mapping), len(columns)))
    seen = set()
    for line in stream:
        if line.strip() == b"!series_matrix_table_end":
            break
        key = assay.unquote(line.partition(b"\t")[0]).decode("ascii")
        if key not in mapping:
            continue
        row = line.rstrip(b"\r\n").split(b"\t")
        require(key not in seen and len(row) == len(header), "Repeated probe or malformed row")
        probes[len(seen)] = mapping[key]
        values[len(seen)] = [assay.number(row[1+j]) for j in columns]
        seen.add(key)
    else:
        raise ValueError("Missing end marker")
    require(len(seen) == len(mapping) and not stream.read().strip(b"\r\n"), "Incomplete map or trailing content")
    return probes, values


def contrast_spec(series, registration):
    if series == "GSE14987":
        titles = [f"{arm}, biological rep{i}" for arm in ("vector control", "EGF stimulation") for i in (1, 2, 3)]
        return dict(series=series, platform="GPL570", minutes=120, controls=3, lab="Wolfer",
                    samples=registration["wolfer_arrays"], titles=titles)
    source = registration["assays"][series]
    # The frozen 596 lists start at time zero and end at 120 and 240 minutes, respectively.
    retain = [0, 1, 6, 7] if series == "GSE33538" else [0, 1, 9]
    return dict(series=series, platform=source["platform"], minutes=source["minutes"][-1], controls=2,
                lab="Weizmann", **{k: [source[k][j] for j in retain] for k in ("titles", "samples")})


def historical():
    path = assay.BASE / "2026-12-18-systems-atlas/issued/metadata.npz"
    with np.load(assay.checked(path, ATLAS), allow_pickle=False) as source:
        atlas, chrom = source["genes"], source["chromosome"]
    require(len(atlas) == 19301 and np.array_equal(atlas, np.unique(atlas)), "Coding reference")
    lookup = {name: i for i, name in enumerate(atlas)}
    panels, notes = {}, {}
    for stage, pin in REGISTRATION.items():
        folder = assay.BASE / f"2026-12-18-systems-{stage}-reference"
        registration = json.loads(assay.checked(folder / "registration.json", pin).read_text())
        mapping_pin = registration["mapping_sha256" if stage == "egf" else "registration_sha256"]
        with gzip.open(assay.checked(folder / "mapping.json.gz", mapping_pin)) as stream:
            catalog = json.load(stream)
        for series in (SERIES[:2] if stage == "egf" else SERIES[2:]):
            spec = contrast_spec(series, registration)
            mapping = {key: lookup[name] for key, name in catalog[series].items() if name in lookup}
            name, expected = registration["sources"][series]
            path = ARCHIVE / name
            with path.open("rb") as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "Source digest")
            with gzip.open(path) as stream:
                probes, values = signals(stream, spec, mapping)
            genes = np.unique(probes)
            panels[series] = Panel(genes, chrom[genes], probes, values, spec["controls"])
            notes[series] = dict(**spec, matrix=expected, mapping=mapping_pin,
                                 genes=len(genes), probes=len(probes), max_multiplicity=int(np.bincount(probes).max()))
    return panels, notes


def percentiles(values, genes, mask):
    """Use the exact 853 rule, extending integer mass beyond int64 for the exon platform."""
    reference = genes[mask]
    counts = np.bincount(reference)
    distinct = np.unique(counts[counts > 0])
    scale = lcm(*map(int, distinct))
    denominator = 2 * scale * int(np.count_nonzero(counts))
    require(denominator > 0, "Empty reference")
    if denominator <= np.iinfo(np.int64).max:
        return assay.percentiles(values, genes, mask)
    weights = {int(n): scale // int(n) for n in distinct}
    order = values[mask].argsort()
    ordered = values[mask][order]
    prefix = list(accumulate((weights[n] for n in counts[reference[order]]), initial=0))
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return np.fromiter(((prefix[i] + prefix[j]) / denominator for i, j in zip(left, right)), float, len(values))


def contrast(a, train):
    mask = np.isin(a.probes, train)
    counts = np.bincount(a.probes)[a.genes]
    offsets = np.cumsum(counts) - counts
    low, high = offsets + (counts - 1) // 2, offsets + counts // 2
    samples = []
    for values in a.values.T:
        p = percentiles(values, a.probes, mask)
        ordered = p[np.lexsort((p, a.probes))]
        samples.append((ordered[low] + ordered[high]) / 2)
    return np.mean(samples[a.controls:], axis=0) - np.mean(samples[:a.controls], axis=0)


def partition(a, key):
    require(key in KEYS, "Unexpected fold")
    groups = assay.folds(a.chrom)
    hold = np.isin(groups, [int(k) for k in key])
    train, test = a.genes[~hold], a.genes[hold]
    y = contrast(a, train)
    return dict(train=train, y=y[~hold], test=test), dict(test=test, y=y[hold]), groups


def write(dest, panels, info):
    require(set(panels) == set(SERIES), "Incomplete historical set")
    dest.mkdir(mode=0o700, exist_ok=False)
    report = dict(study=858, **info, visible={}, truth={}, calibration={})

    def save(role, key, packet):
        name = f"{series}/fold{key}.npz"
        path = dest / role / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, **packet)
        report[role][name] = assay.digest(path)

    for series, a in panels.items():
        require(np.array_equal(a.genes, np.unique(a.probes)) and set(assay.folds(a.chrom)) == set(range(4))
                and a.values.shape[0] == len(a.probes) and np.isfinite(a.values).all()
                and 0 < a.controls < a.values.shape[1], "Invalid historical panel")
        for key in KEYS:
            visible, truth, groups = partition(a, key)
            save("visible", key, visible)
            save("truth", key, truth)
            if len(key) == 2:
                for outer, inner in (key, key[::-1]):
                    select = groups[np.searchsorted(a.genes, truth["test"])] == int(inner)
                    save("calibration", f"{outer}_{inner}", {k: v[select] for k, v in truth.items()})
    return report


def reconstruct(a, train):
    """Second calculation by weighted histograms and grouped NumPy medians."""
    labels, owner, counts = np.unique(a.probes, return_inverse=True, return_counts=True)
    mass = (np.isin(labels, train).astype(float) / counts)[owner]
    p = np.empty_like(a.values)
    for j, x in enumerate(a.values.T):
        bins, index = np.unique(x, return_inverse=True)
        weights = np.bincount(index, weights=mass, minlength=len(bins))
        p[:, j] = ((np.cumsum(weights) - weights / 2) / len(train))[index]
    sorted_probes = np.argsort(owner)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    medians = np.empty((len(labels), p.shape[1]))
    for count in np.unique(counts):
        chosen = counts == count
        rows = sorted_probes[starts[chosen, None] + np.arange(count)]
        medians[chosen] = np.median(p[rows], axis=1)
    return medians[:, a.controls:].mean(1) - medians[:, :a.controls].mean(1)


def verify(dest, report, panels):
    largest = 0.
    packet_counts = {"visible": 30, "truth": 30, "calibration": 36}
    for role, expected in packet_counts.items():
        require(len(report[role]) == expected, "Packet count")
    for series, a in panels.items():
        groups = assay.folds(a.chrom)
        for key in KEYS:
            hold = np.array([str(g) in key for g in groups])
            targets = reconstruct(a, a.genes[~hold])
            checks = [("visible", key, ~hold), ("truth", key, hold)]
            if len(key) == 2:
                checks.extend(("calibration", f"{outer}_{inner}", groups == int(inner))
                              for outer, inner in (key, key[::-1]))
            for role, label, selected in checks:
                name = f"{series}/fold{label}.npz"
                path = assay.checked(dest / role / name, report[role][name])
                expected = {"test": a.genes[selected if role == "calibration" else hold]}
                if role == "visible":
                    expected["train"] = a.genes[~hold]
                with np.load(path, allow_pickle=False) as packet:
                    require(set(packet.files) == expected.keys() | {"y"}, "Packet fields")
                    for field, indices in expected.items():
                        require(packet[field].dtype == np.int64 and np.array_equal(packet[field], indices),
                                "Exclusion mismatch")
                    y = packet["y"]
                    require(y.dtype == np.float64 and y.shape == targets[selected].shape and
                            np.isfinite(y).all() and (np.abs(y) <= 1).all(), "Target shape or range")
                    largest = max(largest, float(np.max(np.abs(y - targets[selected]))))
    require(largest < 1e-11, "Histogram reconstruction disagrees")
    return dict(packets=packet_counts, max_abs_error=largest)


def stamp():
    paths = ("scripts/systems_egf_rank_folds.py", "tests/test_systems_egf_rank_folds.py",
             "scripts/systems_egf_assay.py", "scripts/systems_polymerase_controls.py")
    repo = assay.REPO
    assay.checked(repo / paths[2], READER)
    assay.checked(repo / paths[3], assay.FOLDS)
    assay.checked(repo / "docs/repeat_systems_egf_rank_folds_plan.md", PLAN)
    return {path: assay.digest(repo / path) for path in paths}


def issue(dest):
    code = stamp()
    panels, notes = historical()
    info = dict(plan=PLAN, code=code, historical=True, synthetic=False, panels=notes, atlas=ATLAS,
                registration=REGISTRATION, endpoint="EGF minus control mean within-array gene percentile")
    report = write(dest, panels, info)
    report["verification"] = verify(dest, report, panels)
    with (dest / "issued.json").open("x") as stream:
        print(json.dumps(report, indent=2, sort_keys=True), file=stream)
    return report


if __name__ == "__main__":
    destination = Path(sys.argv[1]) / "issued"
    receipt = issue(destination)
    print("Verified", receipt["verification"])
    print("Saved", assay.digest(destination / "issued.json"))
