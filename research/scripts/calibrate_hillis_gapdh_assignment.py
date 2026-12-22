"""Calibrate the three alternative peptide assignments with an independent whole-proteome spectrum sample."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from operator import itemgetter

from review_hillis_weak_myc import search_parameters
from score_myc_raw_spectra import is_decoy, read_comet, sequence_competition
from search_myc_raw_fraction import FROZEN, checksum

RESULTS = Path(__file__).resolve().parents[1] / "results"


def estimate_q(calibration, test_scores):
    groups = defaultdict(lambda: [0, 0])
    for score, decoy in calibration:
        groups[score][decoy] += 1
    # Evaluation-only scores are empty bins and contribute neither targets nor decoys.
    for score in test_scores:
        groups[score]
    targets = decoys = 0
    observed = {}
    for score, (t, d) in sorted(groups.items(), key=itemgetter(0)):
        targets += t
        decoys += d
        observed[score] = min(1., (decoys + 1) / max(1, targets))
    lowest = 1.
    for score in reversed(observed):
        lowest = min(lowest, observed[score])
        observed[score] = lowest
    return {v: observed[v] for v in test_scores}


def run_plex(folder, work, plex, test, sealed):
    source = folder / plex / "masked.mgf"
    params = folder / plex / "hillis.params"
    if checksum(source) != sealed["masked.mgf"] or checksum(params) != sealed["hillis.params"]:
        raise ValueError("Original masked input changed")
    out = work / plex
    out.mkdir(exist_ok=True)
    config = search_parameters(params.read_text(), "modified").replace("num_output_lines = 10", "num_output_lines = 1")
    (out / "calibration.params").write_text(config)
    total = sampled = 0
    kept_tests = set()
    with source.open() as original, (out / "sample.mgf").open("w") as sample:
        for line in original:
            if line.startswith("BEGIN IONS"):
                block, scan = [], None
            block.append(line)
            if line.startswith("SCANS="):
                scan = int(line.split("=")[1])
            if line.startswith("END IONS"):
                total += 1
                bucket = sha256(f"Hillis-PXD052217-{plex}-{scan}".encode()).digest()[:8]
                if scan in test or int.from_bytes(bucket, "big") % 8 == 0:
                    sample.writelines(block)
                    if scan in test:
                        kept_tests.add(scan)
                    else:
                        sampled += 1
    if kept_tests != set(test):
        raise ValueError("Missing test spectra")
    with (out / "search.log").open("w") as log:
        subprocess.run([str(folder / "comet"), "-Pcalibration.params", "sample.mgf"], cwd=out,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if "Search end:" not in (out / "search.log").read_text():
        raise ValueError("Calibration search incomplete")
    return dict(source_ms2=total, sampled_without_test=sampled, test_scans=sorted(test),
                digests={f: checksum(out/f) for f in ("sample.mgf", "sample.txt", "calibration.params")})


def calibrate(folder):
    native = RESULTS / "hillis_native_masked_sequence_receipt.json.gz"
    sealed = json.loads(gzip.decompress(native.read_bytes()))
    if checksum(folder/"comet") != FROZEN["comet"] or checksum(folder/"human.fasta") != FROZEN["database"]:
        raise ValueError("Changed search tool or database")
    tests = {p: set() for p in "ABCD"}
    for row in sealed["MYC_winners"]:
        if row["sequence"] == "VLRQISNNR":
            tests[row["plex"]].add(row["scan"])
    work = folder / "gapdh-calibration"
    work.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {p: workers.submit(run_plex, folder, work, p, tests[p], sealed["searches"][p]["file_sha256"])
                for p in "ABCD"}
        searches = {p: thread.result() for p, thread in jobs.items()}
    training, heldout, random_myc = [], [], []
    for p in "ABCD":
        for scan, row in read_comet(work/p/"sample.txt").items():
            if scan in tests[p]:
                heldout.append(dict(plex=p, **row))
                continue
            training.append(row)
            if "sp|P01106|MYC_HUMAN" in re.split(r"[,;]", row["protein"]):
                random_myc.append(dict(plex=p, **row))
    checks = [*heldout, *random_myc]
    if len(heldout) != 3:
        raise ValueError("Incomplete held-out evaluation")
    for field, sequence_key in (("spectrum_q",None), ("sequence_q","plain_peptide"), ("peptidoform_q","modified_peptide")):
        # A modified mass contains a decimal point. Remove exactly the two flanks instead.
        def key(row):
            peptide = row[sequence_key]
            return (peptide[2:-2] if sequence_key == "modified_peptide" else peptide).replace("I","L")

        def score(row):
            return float(row["e-value"])
        if sequence_key:
            by_sequence, _ = sequence_competition((key(r), score(r), is_decoy(r)) for r in training)
            background = list(by_sequence.values())
            significance = [min(score(row), by_sequence.get(key(row), (1e10, False))[0]) for row in checks]
        else:
            by_sequence = {}
            background = [(score(r), is_decoy(r)) for r in training]
            significance = [score(row) for row in checks]
        q = estimate_q(background, significance)
        for row, value in zip(checks, significance):
            row[field] = 1 if sequence_key and by_sequence.get(key(row), (None,False))[1] else q[value]
    return dict(search=searches, native_receipt=checksum(native), random_winners=len(training),
                random_decoys=sum(map(is_decoy, training)), heldout=heldout, random_MYC=random_myc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    report = calibrate(args.source.resolve())
    encoded = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (RESULTS/"hillis_gapdh_calibrated.json.gz").write_bytes(gzip.compress(encoded, mtime=0))
