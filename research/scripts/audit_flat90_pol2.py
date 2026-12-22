"""Replay the signed polymerase challenge and audit its normalization from author tag metadata."""
import argparse
import math
import tarfile
from pathlib import Path
from statistics import mean

import score_flat90_pol2 as study


def author_canonical_total(text):
    totals = {}
    for line in text.splitlines():
        fields = line.split("\t")
        if fields[0] in study.CHROMS | {"genome"}:
            study.common.require(fields[0] not in totals, "Duplicate author chromosome metadata")
            totals[fields[0]] = float(fields[2])
    return sum(v for chrom, v in totals.items() if chrom in study.CHROMS), totals["genome"]


def recount_foxo3(path, locus):
    """Independently count HOMER one-based endpoints by direct interval tests on each read."""
    intervals = locus["intervals"]
    counts = dict.fromkeys(intervals, 0.)
    start = min(a for pieces in intervals.values() for a, _ in pieces)
    end = max(b for pieces in intervals.values() for _, b in pieces)
    total = None
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name == "tagInfo.txt":
                total = author_canonical_total(archive.extractfile(member).read().decode())
            if name != locus["chrom"] + ".tags.tsv":
                continue
            for line in archive.extractfile(member):
                fields = line.split(b"\t")
                position = int(fields[2])
                if start < position <= end:
                    for kind, pieces in intervals.items():
                        if any(a < position <= b for a, b in pieces):
                            counts[kind] += float(fields[4])
    study.common.require(total is not None, "Missing author tag counts")
    return total, counts


def audit(raw):
    result_path = study.common.RESULTS / "flat90_pol2_score.json.gz"
    reg, frozen = study.common.read_json(study.REG), study.common.read_json(study.SEAL)
    study.common.require(study.seal(frozen["arms"], reg) == frozen and reg == study.registration(raw),
                         "Study registration or predictions changed")
    # The shared save function checks byte-for-byte identity when evidence already exists.
    original_sha = study.common.sha(result_path)
    replay = study.evaluate(raw, reg, frozen)
    study.common.save(result_path, replay)
    verified, canonical = {}, []
    for i, sample in enumerate(study.SAMPLES):
        source = raw / reg["urls"][sample].split("/")[-1]
        totals, counts = recount_foxo3(source, reg["windows"]["FOXO3"])
        study.common.require(totals[0] == replay["library_tags"][i], "Author canonical denominator mismatch")
        for kind, weight in counts.items():
            study.common.require(weight == replay["region_counts"]["FOXO3"][kind][i], "FOXO3 recount disagrees")
        canonical.append(totals[0])
        verified[sample] = dict(author_canonical_tags=totals[0], author_total_tags=totals[1], foxo3_tags=counts)
    curves = {}
    for name, factors in [("canonical_tags", canonical), ("genome_bin_ratios", replay["genome_bin_size_factors"])]:
        m = [mean(verified[study.SAMPLES[j]]["foxo3_tags"]["early_body"]/factors[j] for j in [i, i+1])
             for i in (0, 2, 4)]
        curves[name] = [math.log2(v/m[0]) for v in m]
    study.common.require(curves["canonical_tags"] == replay["observed_log2"]["early_body"]["FOXO3"],
                         "Independent FOXO3 group normalization disagrees")
    return dict(series=study.SERIES, score_sha256=original_sha, full_replay_byte_identical=True,
                registration_sha256=study.common.sha(study.REG), seal_sha256=study.common.sha(study.SEAL),
                auditor_sha256=study.common.sha(Path(__file__)), verified_libraries=verified, foxo3_early_body_log2=curves,
                background_bins=replay["calibration_bins"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    study.common.save(study.common.RESULTS/"flat90_pol2_replay.json", audit(parser.parse_args().raw))
