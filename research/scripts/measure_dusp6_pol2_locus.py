"""Measure RNA polymerase II occupancy at the human DUSP6 locus in GSE94062."""
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile
from urllib.request import urlopen


LIBRARIES = (
    (2467770, "untreated_1", 0, 54962933), (2467771, "untreated_2", 0, 50647701),
    (2467776, "e20_1", 20, 62319135), (2467777, "e20_2", 20, 42377418),
    (2467778, "e60_1", 60, 53250040), (2467779, "e60_2", 60, 57798848),
)
# hg19, one-based inclusive. NM_001946.4 and NM_022652.4 have the same TSS.
# ENST00000279488.7 extends upstream. ChIP tag strand describes the sequenced
# DNA fragment and does not identify the transcribed strand.
REGIONS = {
    "refseq_promoter": (89746278 - 249, 89746278 + 250),
    "extended_transcript_promoter": (89747048 - 249, 89747048 + 250),
    "distal_gene_body": (89741012, 89741012 + 1499),
    "whole_body_after_500nt": (89741012, 89746278 - 500),
}


def read_info(payload):
    lines = payload.decode().splitlines()
    if lines[0].split("\t")[:3] != ["name", "Unique Positions", "Total Tags"]:
        raise ValueError("Unknown HOMER tagInfo columns")
    rows = list(csv.reader(lines[1:], delimiter="\t"))
    genome, = [row for row in rows if row and row[0] == "genome"]
    chrom, = [row for row in rows if row and row[0] == "chr12"]
    fragment, = [int(row[0].split("=")[1]) for row in rows if row and row[0].startswith("fragmentLengthEstimate=")]
    count = (int(chrom[1]), float(chrom[2]))
    total = float(genome[2])
    if not (math.isfinite(total) and 0 < count[0] <= count[1] <= total and 0 < fragment < 1500):
        raise ValueError("Invalid chromosome, library or fragment scale")
    return total, fragment, count


def count_tags(stream, regions, fragment):
    counts = {method: dict.fromkeys(regions, 0.) for method in ("tag_start", "estimated_center")}
    # Only positions near the gene can contribute. Count the entire chromosome
    # separately to verify the selected member and its reported multiplicities.
    lo = min(a for a, _ in regions.values()) - fragment
    hi = max(b for _, b in regions.values()) + fragment
    positions = 0
    total = 0.
    for line in stream:
        _, chrom, coordinate, orientation, multiplicity, _ = line.rstrip(b"\r\n").split(b"\t")
        position, weight = int(coordinate), float(multiplicity)
        if chrom != b"chr12" or orientation not in (b"0", b"1") or not math.isfinite(weight) or weight <= 0 or position < 1:
            raise ValueError("Invalid chromosome 12 tag")
        positions += 1
        total += weight
        if lo <= position <= hi:
            midpoint = position + (fragment // 2) * (1 if orientation == b"0" else -1)
            for name, (start, end) in regions.items():
                if start <= position <= end:
                    counts["tag_start"][name] += weight
                if start <= midpoint <= end:
                    counts["estimated_center"][name] += weight
    return counts, (positions, total)


def library(accession, label, minutes, length):
    name = f"GSM{accession}_Pol2_{label}.tag.tar.gz"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2467nnn/GSM{accession}/suppl/{name}"
    with urlopen(url, timeout=40) as response:
        payload = response.read(length + 1)
    if len(payload) != length:
        raise ValueError("Unexpected archive size")
    selected = {}
    with tarfile.open(fileobj=gzip.GzipFile(fileobj=io.BytesIO(payload)), mode="r|", bufsize=131072) as archive:
        for member in archive:
            key = member.name.rsplit("/", 1)[-1]
            if key in ("tagInfo.txt", "chr12.tags.tsv"):
                if key in selected or not member.isfile() or member.size > 40 * 1024**2:
                    raise ValueError("Invalid or repeated selected member")
                selected[key] = archive.extractfile(member).read()
    total, fragment, expected_count = read_info(selected["tagInfo.txt"])
    counts, observed_count = count_tags(io.BytesIO(selected["chr12.tags.tsv"]), REGIONS, fragment)
    if observed_count[0] != expected_count[0] or not math.isclose(observed_count[1], expected_count[1], rel_tol=1e-7):
        raise ValueError(f"Chromosome 12 totals disagree for {accession}: {observed_count}, {expected_count}")
    return dict(GSM=accession, time_minutes=minutes, url=url, compressed_bytes=length,
                archive_sha256=hashlib.sha256(payload).hexdigest(), total_tags=total,
                chr12_positions=observed_count[0], chr12_tags=observed_count[1],
                estimated_fragment_length=fragment, regional_tags=counts)


def main():
    records = [library(*item) for item in LIBRARIES]
    comparisons = {}
    for method in ("tag_start", "estimated_center"):
        comparisons[method] = {}
        for name in REGIONS:
            groups = {time: [r["regional_tags"][method][name] * 1e6 / r["total_tags"]
                             for r in records if r["time_minutes"] == time] for time in (0, 20, 60)}
            if any(len(group) != 2 for group in groups.values()) or statistics.mean(groups[0]) <= 0:
                raise ValueError("Missing library or positive untreated reference")
            comparisons[method][name] = {
                "tags_per_million_by_time": groups,
                "group_mean_over_untreated": {time: statistics.mean(group) / statistics.mean(groups[0])
                                              for time, group in groups.items()}}
    return dict(study="GSE94062", assay="RNA polymerase II (RPB1 NTD) ChIP-seq in MCF10A",
                genome="hg19", regions_one_based_inclusive=REGIONS, libraries=records, comparisons=comparisons,
                normalized_to="genome total tag multiplicity", no_input_subtraction=True,
                not_direct_synthesis_or_strand_specific=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, allow_nan=False))
