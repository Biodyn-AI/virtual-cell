"""Study 632. Collect parental MCF10A chromatin around unique MANE Select starts."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


SOURCE = "52e30dd36f5de682b906ecc5e889ac57a6de813de45430fd95287cdbe43faa61"
PLAN = "2bd7427ff141636c6f3b2d02802c67614b0a4f3eb8e88826549b6c83905b4b1c"
CLARIFICATION = "852cc4a1228388c9d635506443d313d83ef0c88e9af5d05c9beebc9ea5ceb2b6"
ATLAS = "76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62"
CHANNELS = ["ATAC_growth", "ATAC_low_EGF", "H3K4me3", "H3K27ac",
            "H3K4me1", "H3K27me3", "H3K9me3"]
# GRCh38 primary chromosomes. Require both the RefSeq version and GTF chromosome.
ACCESSIONS = {str(i) if i < 23 else "X": f"NC_{i:06d}.{v}" for i, v in enumerate(
    [11, 12, 12, 12, 10, 12, 14, 11, 12, 11, 10, 12, 11, 9, 10, 10,
     11, 10, 10, 11, 9, 11, 11], start=1)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unverified file {path}")


def windows(start, end, strand, length):
    """Convert closed one-based coordinates into full half-open BED windows."""
    if not 1 <= start <= end <= length or strand not in ("+", "-"):
        raise ValueError("Invalid transcript")
    tss = (start if strand == "+" else end) - 1
    upstream = tss - 10000 if strand == "+" else tss + 10000

    def span(midpoint, radius):
        lo, hi = midpoint-radius, midpoint+radius+1
        return (lo, hi) if 0 <= lo < hi <= length else None

    return span(tss, 1000), span(tss, 250), span(upstream, 1000)


def match(entries, ensembl, chrom, gtf):
    """Check all independent identifiers before assigning a transcript."""
    if chrom not in ACCESSIONS:
        return "excluded_chr"
    if not ensembl:
        return "missing_ensembl"
    if len(entries) != 1:
        return "ambiguous" if entries else "no_select"
    entry = entries[0]
    if entry["Ensembl_Gene"].split(".")[0] != ensembl:
        return "ensembl_mismatch"
    if entry["GRCh38_chr"] != ACCESSIONS[chrom]:
        return "chromosome_mismatch"
    location = (entry["Ensembl_Gene"], chrom, int(entry["chr_start"]),
                int(entry["chr_end"]), entry["chr_strand"])
    if gtf.get(entry["Ensembl_nuc"]) != [location]:
        return "gtf_mismatch"
    return "eligible"


def intersect(span, ordered_peaks):
    """Union length within the window, count of records and native peak maximum."""
    if span is None:
        return np.nan, np.nan, np.nan
    lo, hi = span
    cursor = lo
    bp = count = 0
    signal = -math.inf
    for start, end, value in ordered_peaks:
        if start >= hi or end <= lo:
            continue
        count += 1
        signal = max(signal, value)
        bp += max(0, min(hi, end) - max(start, cursor))
        cursor = max(cursor, end)
    return bp, count, signal if count else np.nan


def scan(spans, peaks):
    """Bound each search by start and running maximum end, even for nested peaks."""
    ordered = sorted(peaks)
    starts = [p[0] for p in ordered]
    ends = np.maximum.accumulate([p[1] for p in ordered]).tolist()
    values = np.full((len(spans), 3), np.nan)
    for i, span in enumerate(spans):
        if span is not None:
            left = bisect_right(ends, span[0])
            right = bisect_left(starts, span[1])
            values[i] = intersect(span, ordered[left:right])
    return values


def shared_windows(spans):
    """Flag equal-width promoter intervals intersecting another eligible promoter."""
    order = sorted(range(len(spans)), key=spans.__getitem__)
    shared = np.zeros(len(spans), bool)
    for i, j in zip(order, order[1:]):
        if spans[i][1] > spans[j][0]:
            shared[i] = shared[j] = True
    return shared


def transcripts(root):
    by_hgnc, gtf = defaultdict(list), defaultdict(list)
    with gzip.open(root / "MANE.GRCh38.v1.4.summary.txt.gz", "rt") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if record["MANE_status"] == "MANE Select":
                by_hgnc[record["HGNC_ID"]].append(record)
    with gzip.open(root / "MANE.GRCh38.v1.4.ensembl_genomic.gtf.gz", "rt") as source:
        for line in source:
            if "\ttranscript\t" not in line or 'tag "MANE_Select"' not in line:
                continue
            chrom, _, _, start, end, _, strand, _, attributes = line.split("\t")
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', attributes))
            gtf[attrs["transcript_id"]].append((
                attrs["gene_id"], chrom.removeprefix("chr"), int(start), int(end), strand))
    return by_hgnc, gtf


def promoter_map(root, catalog, sizes):
    by_hgnc, gtf = transcripts(root)
    rows = defaultdict(list)
    attrs = []
    for i, (hgnc_id, ensembl, chrom) in enumerate(zip(
            catalog["hgnc_id"], catalog["ensembl"], catalog["chromosome"], strict=True)):
        entries = by_hgnc[hgnc_id]
        status = match(entries, ensembl, chrom, gtf)
        if status == "eligible":
            e = entries[0]
            spans = windows(int(e["chr_start"]), int(e["chr_end"]),
                            e["chr_strand"], sizes[chrom])
            if spans[0] is not None:
                rows[chrom].append((i, *spans))
                attrs.append((status, e["Ensembl_nuc"], e["chr_strand"],
                              spans[0][0]+1000, spans[2] is not None))
                continue
            status = "edge"
        attrs.append((status, "", "", -1, False))
    keys = ["reason", "transcript", "strand", "tss0", "upstream_eligible"]
    out = dict(zip(keys, map(np.asarray, zip(*attrs)), strict=True))
    out["eligible"] = out["reason"] == "eligible"
    out["promoter_shared"] = np.zeros(len(attrs), bool)
    for records in rows.values():
        idx, promoters, _, _ = zip(*records)
        out["promoter_shared"][list(idx)] = shared_windows(promoters)
    return rows, out


def absent(name, tracks, required):
    """Vanderbilt supplied autosomes only. Do not assign zero to the missing X."""
    missing = sorted(set(required) - set(tracks))
    if missing and not (name == "ATAC_low_EGF" and missing == ["X"]):
        raise ValueError(f"Missing primary chromosome in {name}")
    return missing


def read_peaks(path, sizes):
    peaks = defaultdict(list)
    skipped = 0
    columns = 10 if "narrowPeak" in path.name else 9
    with gzip.open(path, "rt") as stream:
        for line in stream:
            fields = line.rstrip().split("\t")
            if len(fields) != columns:
                raise ValueError(f"Malformed interval in {path.name}")
            chrom = fields[0].removeprefix("chr")
            if chrom not in ACCESSIONS:
                skipped += 1
                continue
            start, end, signal = int(fields[1]), int(fields[2]), float(fields[6])
            if not (0 <= start < end <= sizes[chrom] and 0 <= signal < math.inf):
                raise ValueError(f"Invalid coordinate or signal in {path.name}")
            peaks[chrom].append((start, end, signal))
    return peaks, {"used": sum(map(len, peaks.values())), "other": skipped}


def summarize(out, mask):
    keep = mask & out["eligible"]
    has = out["overlap_bp"][keep] > 0
    available = out["available"][keep]
    paired = available[:, :2].all(axis=1)
    upstream = keep & out["upstream_eligible"]
    return dict(genes=int(mask.sum()), eligible=int(keep.sum()),
                shared=int(out["promoter_shared"][keep].sum()),
                available=available.sum(axis=0).tolist(),
                promoters=has.sum(axis=0).tolist(),
                core=(out["core_bp"][keep] > 0).sum(axis=0).tolist(),
                upstream_eligible=int(upstream.sum()),
                upstream_available=out["available"][upstream].sum(axis=0).tolist(),
                upstream=(out["upstream_bp"][upstream] > 0).sum(axis=0).tolist(),
                atac_paired=int(paired.sum()),
                both_atac=int(has[paired, :2].all(axis=1).sum()),
                either_atac=int(has[paired, :2].any(axis=1).sum()),
                both_k4me3_k27ac=int(has[:, 2:4].all(axis=1).sum()),
                all_four=int(has[:, :4].all(axis=1).sum()))


def issue(atlas, source, target):
    require(source / "plan.md", PLAN)
    require(source / "missingness.md", CLARIFICATION)
    require(source / "source.sha256", SOURCE)
    for line in (source / "source.sha256").read_text().splitlines():
        sha, filename = line.split()
        require(source / filename, sha)
    require(atlas / "issued.json", ATLAS)
    require(atlas / "metadata.npz", json.loads(
        (atlas / "issued.json").read_text())["files"]["metadata.npz"])
    with np.load(atlas / "metadata.npz") as archive:
        catalog = {k: archive[k] for k in ("genes", "hgnc_id", "chromosome", "ensembl",
                                          "modeled", "pathway_reachable", "gpr_reachable")}
    n = len(catalog["genes"])
    if n != 19301 or len(set(catalog["hgnc_id"])) != n:
        raise ValueError("Unexpected coding catalog")
    root = source / "sources"
    sizes = {k.removeprefix("chr"): int(v) for k, v in csv.reader(
        (root / "hg38.chrom.sizes").read_text().splitlines(), delimiter="\t")}
    rows, out = promoter_map(root, catalog, sizes)
    out.update({k: catalog[k] for k in ("genes", "hgnc_id", "chromosome", "ensembl")})
    out["channels"] = np.array(CHANNELS)
    for name in ("overlap_bp", "peak_count", "max_signal", "core_bp", "upstream_bp"):
        out[name] = np.full((n, len(CHANNELS)), np.nan)
    sources = {}
    urls = (source / "urls.txt").read_text().splitlines()[3:]
    for j, (name, url) in enumerate(zip(CHANNELS, urls, strict=True)):
        peaks, counts = read_peaks(root / url.split("/")[-1], sizes)
        sources[name] = dict(url=url, missing=absent(name, peaks, ACCESSIONS), **counts)
        for chrom, records in rows.items():
            if chrom not in peaks:
                continue
            idx, promoters, core, upstream = zip(*records)
            main = scan(promoters, peaks[chrom])
            for key, values in zip(("overlap_bp", "peak_count", "max_signal"), main.T):
                out[key][list(idx), j] = values
            out["core_bp"][list(idx), j] = scan(core, peaks[chrom])[:, 0]
            out["upstream_bp"][list(idx), j] = scan(upstream, peaks[chrom])[:, 0]
    out["available"] = np.isfinite(out["overlap_bp"])
    direct = catalog["modeled"]
    linked = catalog["pathway_reachable"] | catalog["gpr_reachable"]
    groups = {"all": np.ones(n, bool), "modeled": direct,
              "linked_only": linked & ~direct, "remaining": ~linked & ~direct}
    coverage = dict(channels=CHANNELS, sources=sources,
                    reasons=Counter(out["reason"]),
                    panels={k: summarize(out, mask) for k, mask in groups.items()})
    target.mkdir(exist_ok=False)
    np.savez_compressed(target / "priors.npz", **out)
    (target / "coverage.json").write_text(json.dumps(coverage, indent=2)+"\n")
    receipt = dict(study=632, plan=PLAN, clarification=CLARIFICATION, source=SOURCE, atlas=ATLAS,
                   issuer=digest(Path(__file__)), channels=CHANNELS,
                   files={k: digest(target / k) for k in ("priors.npz", "coverage.json")})
    (target / "issued.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path, help="Study 622 issued directory")
    parser.add_argument("source", type=Path, help="Study 632 working directory")
    parser.add_argument("target", type=Path, help="New output directory")
    args = parser.parse_args()
    issue(args.atlas, args.source, args.target)
