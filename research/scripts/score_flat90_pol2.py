"""Measure relative gene-body and promoter occupancy from frozen GSE94062 RPB1 tag libraries."""
import argparse
import gzip
import io
import math
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from score_flat90_protocol_challenge import REGISTRATION, common, score_panel


SERIES = "GSE94062"
CHROMS = {"chr" + str(i) for i in range(1, 23)} | {"chrX", "chrY"}
SAMPLES = ["GSM2467770", "GSM2467771", "GSM2467776", "GSM2467777", "GSM2467778", "GSM2467779"]
TITLES = ["Pol2_untreated_1", "Pol2_untreated_2", "Pol2_e20_1", "Pol2_e20_2", "Pol2_e60_1", "Pol2_e60_2"]
HOURS = [12, 18, 24]
MINUTES = [0, 20, 60]
PROTOCOL = common.ROOT / "docs/FLAT90_POL2_CHALLENGE.md"
REG = common.RESULTS / "flat90_pol2_registration.json.gz"
SEAL = common.RESULTS / "flat90_pol2_freeze.json"
ZEISEL = common.RESULTS / "zeisel_precursor_curves.json.gz"
BIN_SIZE = 100_000


def relative_window(start, end, strand, left, right):
    return (start + left, start + right) if strand == "+" else (end - right, end - left)


def cut_mask(interval, gaps):
    """Subtract any intersecting annotated spans from a half-open interval without double counting."""
    left, right = interval
    remaining = []
    for start, end in sorted(gaps):
        if end <= left or start >= right:
            continue
        if start > left:
            remaining.append((left, start))
        left = max(left, end)
    if left < right:
        remaining.append((left, right))
    return remaining


def windows(raw, identity):
    aliases = {name: g for g, row in identity.items() for name in row["accepted_symbols"]}
    records, spans = defaultdict(list), defaultdict(set)
    with gzip.open(raw / "hg19-refGene.txt.gz", "rt") as stream:
        for line in stream:
            row = line.strip().split("\t")
            accession, chrom, strand = row[1:4]
            if chrom not in CHROMS:
                continue
            start, end, cds_start, cds_end = map(int, row[4:8])
            gene = aliases.get(row[12], row[12])
            spans[chrom].add((start, end, gene))
            if gene in identity and accession.startswith("NM_"):
                exons = zip(map(int, row[9].strip(",").split(",")), map(int, row[10].strip(",").split(",")))
                cds_bases = sum(max(0, min(b, cds_end) - max(a, cds_start)) for a, b in exons)
                records[gene].append((chrom, strand, start, end, accession, cds_bases))
    out = {}
    for gene in sorted(identity):
        choices = records[gene]
        if not choices or len({(r[0], r[1]) for r in choices}) != 1:
            out[gene] = {"exclusion": "No single canonical chromosome and strand with coding RefSeq transcript"}
            continue
        chrom, strand, start, end, accession, _ = sorted(choices, key=lambda r: (-r[5], r[2]-r[3], r[4]))[0]
        if any(r[3] <= start or r[2] >= end for r in choices):
            out[gene] = {"exclusion": "Disjoint RefSeq loci"}
            continue
        other = {(a, b) for a, b, g in spans[chrom] if g != gene and a < end+300 and b > start-300}
        starts = {relative_window(r[2], r[3], r[1], -30, 300) for r in choices}
        intervals, lengths = {}, {}
        for name, left, right, minimum in [("promoter", -30, 300, 100), ("early_body", 2000, min(10000, end-start), 1000),
                                             ("full_body", 2000, end-start, 1000)]:
            window = relative_window(start, end, strand, left, right)
            unmasked = cut_mask(window, other if name == "promoter" else other | starts)
            length = sum(b-a for a, b in unmasked)
            intervals[name] = [list(piece) for piece in unmasked] if length >= minimum else []
            lengths[name] = length
        out[gene] = dict(chrom=chrom, strand=strand, accession=accession, intervals=intervals, lengths=lengths)
    return out


def registration(raw):
    source = common.read_json(REGISTRATION)
    training = common.read_json(ZEISEL)
    curves, supported = {}, []
    for g in source["identity"]:
        row = training["genes"][g]
        if row["eligible"]:
            supported.append(g)
            curves[g] = [2**(.5*row["precursor_log2"][training["minutes"].index(t)]) for t in MINUTES]
        else:
            curves[g] = [1.] * len(MINUTES)
    sample_blocks = {b.splitlines()[0]: b for b in (raw / "samples.soft").read_text().split("^SAMPLE = ")[1:]}
    urls = {}
    for gsm, title in zip(SAMPLES, TITLES):
        b = sample_blocks[gsm].splitlines()
        common.require(f"!Sample_title = {title}" in b and "!Sample_characteristics_ch1 = cell line: MCF10A" in b,
                       "Deposited sample identity mismatch")
        urls[gsm], = [line.split(" = ")[1].replace("ftp://", "https://") for line in b
                      if line.startswith("!Sample_supplementary_file_1 = ")]
    return dict(windows=windows(raw, source["identity"]), targeted=source["targeted"], urls=urls,
                empirical=curves, empirical_supported=sorted(supported), source_sha256={
                    p.name: common.sha(p) for p in (raw/"hg19-refGene.txt.gz", raw/"series.soft", raw/"samples.soft",
                        raw/"article.xml", PROTOCOL, REGISTRATION, ZEISEL)})


def predictions(arm, hours, genes):
    path = common.RESULTS / f"flat90_pol2_{arm}_{hours}h.json.gz"
    doc = common.read_json(path)
    common.require(doc["series"] == SERIES and doc["minutes"] == MINUTES and doc["withdrawal_h"] == hours and
                   doc["dose_nM"] == 1.56 and doc["reference"] == "own T0" and set(doc["genes"]) == set(genes) and
                   all(math.isfinite(v) and 0 <= v <= 1 for v in doc["all_state_precision"].values()), "Protocol or solver receipt")
    values = {g: row["synthesis_fold"] for g, row in doc["genes"].items()}
    common.require(all(len(v) == 3 and v[0] == 1 and all(math.isfinite(x) and x > 0 for x in v) for v in values.values()),
                   "Invalid synthesis forecast")
    return common.sha(path), values


def seal(arms, reg):
    return dict(arms=arms, forecast_sha256={a: {str(h): predictions(a, h, reg["windows"])[0] for h in HOURS} for a in arms},
                registration_sha256=common.sha(REG), protocol_sha256=common.sha(PROTOCOL),
                code_sha256={p.name: common.sha(p) for p in (Path(__file__), common.ROOT/"scripts/score_flat90_protocol_challenge.py",
                                                             common.ROOT/"scripts/forecast_flat_rna_nuclear_proxies.py")})


def library(path, regions):
    by_chrom = defaultdict(list)
    for gene, row in regions.items():
        for kind, spans in row.get("intervals", {}).items():
            if spans:
                by_chrom[row["chrom"]].append((gene, kind, spans))
    counts, bins = defaultdict(dict), {}
    total, visited = 0., set()
    # Process a single chromosome at a time, accumulating positions and weights from both strands.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            chrom = name.removesuffix(".tags.tsv")
            if chrom not in CHROMS or name == chrom:
                continue
            common.require(chrom not in visited and member.isfile(), "Duplicate canonical chromosome tag file")
            visited.add(chrom)
            table = pd.read_csv(io.BytesIO(archive.extractfile(member).read()), sep="\t", header=None,
                                usecols=[1, 2, 3, 4], dtype={1: "category", 2: np.int64, 3: np.int8, 4: float})
            common.require(set(table[1]) == {chrom} and set(table[3]).issubset({0, 1}), "Invalid HOMER tag layout")
            pos, weights = table[2].to_numpy()-1, table[4].to_numpy()
            common.require(np.all(pos >= 0) and np.isfinite(weights).all() and np.all(weights > 0), "Invalid tag coordinates or weights")
            total += float(weights.sum())
            bin_counts = np.bincount(pos // BIN_SIZE, weights=weights)
            bins.update({(chrom, i): float(v) for i, v in enumerate(bin_counts) if v > 0})
            if np.any(np.diff(pos) < 0):
                order = np.argsort(pos)
                pos, weights = pos[order], weights[order]
            cumulative = np.concatenate(([0.], np.cumsum(weights)))
            for gene, kind, pieces in by_chrom[chrom]:
                indices = np.searchsorted(pos, np.asarray(pieces))
                counts[gene][kind] = float(np.sum(cumulative[indices[:, 1]]-cumulative[indices[:, 0]]))
    common.require(CHROMS - {"chrY"} <= visited and total > 0, "Incomplete canonical chromosome libraries")
    return counts, bins, total


def region_curve(counts, scales, threshold, omit=None):
    if len(counts) != 6 or any(c is None or c < threshold for c in counts):
        return [None] * 3
    means = [mean(counts[i]/scales[i] for i in (start, start+1) if i != omit) for start in (0, 2, 4)]
    return [math.log2(v/means[0]) for v in means]


def scores(models, observed, subsets):
    out = {}
    for name, genes in subsets.items():
        # FOXO3 is a targeted experiment. Restrict this arm to its preregistered target.
        compared = {a: v for a, v in models.items() if not a.startswith("foxo3") or name == "FOXO3"}
        summary, losses = score_panel(compared, observed, genes)
        if losses:
            pairs = [(g, i) for g in losses for i in (1, 2) if abs(observed[g][i]) >= .1]
            summary["direction_eligible_n"] = len(pairs)
            summary["direction_correct_n"] = {
                a: sum(abs(math.log2(models[a][g][i])) >= .01 and math.log2(models[a][g][i])*observed[g][i] > 0
                       for g, i in pairs) for a in summary["mae"] if a != "no_change"}
        out[name] = dict(summary=summary, losses=losses)
    return out


def evaluate(raw, reg, frozen):
    regions = reg["windows"]
    samples, calibrators, sizes, hashes = [], [], [], {}
    for s in SAMPLES:
        path = raw / reg["urls"][s].split("/")[-1]
        counts, bins, total = library(path, regions)
        samples.append(counts)
        calibrators.append(bins)
        sizes.append(total)
        hashes[s] = common.sha(path)
        print(f"Counted {s}: {total:g} canonical tag weight", flush=True)
    excluded_bins = set()
    for r in regions.values():
        for spans in r.get("intervals", {}).values():
            for a, b in spans:
                excluded_bins.update((r["chrom"], i) for i in range(a//BIN_SIZE, (b-1)//BIN_SIZE+1))
    candidate_bins = set.intersection(*(set(c) for c in calibrators)) - excluded_bins
    trusted_bins = sorted(k for k in candidate_bins if all(s[k] >= 20 for s in calibrators))
    common.require(len(trusted_bins) >= 1000, "Insufficient genome-wide reference bins")
    values = np.array([[s[k] for s in calibrators] for k in trusted_bins])
    alternate = np.median(values / np.exp(np.mean(np.log(values), axis=1))[:, None], axis=0).tolist()
    raw_counts = {g: {kind: [s.get(g, {}).get(kind) for s in samples] for kind in ("early_body", "full_body", "promoter")}
                  for g in regions}
    def curves(kind, denominator, threshold=10, omit=None):
        return {g: region_curve(row[kind], denominator, threshold, omit) for g, row in raw_counts.items()}
    primary = curves("early_body", sizes)
    subsets = dict(resolved=sorted(regions), targeted=reg["targeted"], empirical_supported=reg["empirical_supported"],
                   FOXO3=["FOXO3"])
    outcomes, sensitivity = {}, {}
    for h in HOURS:
        models = {a: predictions(a, h, regions)[1] for a in frozen["arms"]}
        models["zeisel_half_precursor"] = reg["empirical"]
        outcomes[str(h)] = scores(models, primary, subsets)
        if h == 18:
            for label, obs in [("median_bin_ratio", curves("early_body", alternate)),
                               ("strict_detection", curves("early_body", sizes, 30)), ("full_body", curves("full_body", sizes))]:
                sensitivity[label] = scores(models, obs, subsets)
            for i, s in enumerate(SAMPLES):
                sensitivity[f"omit_{s}"] = scores(models, curves("early_body", sizes, omit=i), subsets)
    promoter, full = curves("promoter", sizes), curves("full_body", sizes)
    pause = {g: [p-b if p is not None and b is not None else None for p, b in zip(promoter[g], full[g])] for g in regions}
    return dict(series=SERIES, region_counts=raw_counts, library_tags=sizes, genome_bin_size_factors=alternate,
                calibration_bins=len(trusted_bins), libraries=SAMPLES, source_sha256=hashes, freeze_sha256=common.sha(SEAL),
                observed_log2=dict(early_body=primary, full_body=full, promoter=promoter, promoter_to_full_body=pause),
                scenarios=outcomes, sensitivities=sensitivity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["register", "freeze", "score"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--with-foxo3", action="store_true")
    args = parser.parse_args()
    if args.operation == "register":
        common.save(REG, registration(args.raw))
    elif args.operation == "freeze":
        reg = common.read_json(REG)
        common.require(reg == registration(args.raw), "Changed metadata or windows")
        targeted = ["foxo3", "foxo3_turnover"] if args.with_foxo3 else []
        common.save(SEAL, seal(["parent", "candidate", "synthesis"] + targeted, reg))
    else:
        reg, frozen = common.read_json(REG), common.read_json(SEAL)
        common.require(seal(frozen["arms"], reg) == frozen, "Forecasts or registered analysis changed")
        common.save(common.RESULTS/"flat90_pol2_score.json.gz", evaluate(args.raw, reg, frozen))
