"""Recalibrate negative monoisotopic assignments over independent, preselected random controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from extract_myc_raw_spectra import peptide_mass
from score_myc_raw_spectra import (
    competition,
    flank_shares,
    is_decoy,
    pooled_audit,
    protein_ids,
    read_comet,
    sequence_competition,
)
from search_myc_raw_fraction import FROZEN, checksum, relocate_database

ENDING = "SESGSPSAGGHSKPPHSPLVLK"


def offset_params(template, database):
    updated, count = re.subn(r"(?m)^(isotope_error\s*=\s*)2(?=\s*(?:#|$))", r"\g<1>4", template)
    if count != 1:
        raise ValueError("Expected precisely one registered 0/+1/+2 isotope setting")
    return relocate_database(updated, database)


def search_fraction(n, archive, work, comet, parameters):
    origin = archive / f"fraction{n}"
    target = work / f"fraction{n}"
    target.mkdir(exist_ok=True)
    receipt = json.loads((origin / "source.json").read_bytes())
    expected = receipt.get("retained", {}).get("selected.mgf")
    if n == 1 and expected is None:
        expected = "14b83af30f48feb4e4a3bc76fa91d9ab511e2843ee6fcf1b8a2bbc4a623d59f3"
    mgf = target / "selected.mgf"
    if not mgf.exists():
        try:
            os.link(origin / "selected.mgf", mgf)
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            shutil.copy2(origin / "selected.mgf", mgf)
    if checksum(mgf) != expected:
        raise ValueError("Original prepared spectra differ")
    for name in ("reporter-scans.jsonl.gz", "scan-counts.json"):
        if not (target / name).exists():
            (target / name).symlink_to((origin / name).resolve())
    param_file = target / "comet.params"
    param_file.write_text(parameters)
    qfile = target / "search-receipt.json"
    if qfile.exists():
        old = json.loads(qfile.read_bytes())
        if old["params_sha256"] != checksum(param_file) or old["winner_sha256"] != checksum(
            target / "selected.txt"
        ):
            raise ValueError("Prior corrected-isotope search disagrees")
        return target
    with (target / "comet.log").open("w") as log:
        subprocess.run(
            [str(comet), "-P" + str(param_file), str(mgf)], stdout=log, stderr=subprocess.STDOUT, check=True
        )
    record = dict(
        fraction=n,
        raw_sha256=receipt["sha256"],
        original_mgf_sha256=expected,
        params_sha256=checksum(param_file),
        winner_sha256=checksum(target / "selected.txt"),
    )
    qfile.write_text(json.dumps(record, indent=2) + "\n")
    print("Verified isotope-corrected database search", n, flush=True)
    return target


def named_acquisition(directories):
    records = []
    named = None
    survey = None
    for folder in directories:
        with gzip.open(folder / "reporter-scans.jsonl.gz", "rt") as handle:
            random = {r["scan"]: r for r in map(json.loads, handle) if r["random_control"]}
        for scan, row in read_comet(folder / "selected.txt").items():
            if scan in random:
                records.append((row["plain_peptide"], float(row["e-value"]), is_decoy(row)))
                if folder.name == "fraction22" and scan == 34238:
                    named = row
                    survey = random[scan]
    if named is None:
        raise ValueError("The declared random scan is absent from corrected competition")
    spectrum_q = competition((score, decoy) for _, score, decoy in records)
    sequences, peptide_q = sequence_competition(records)
    expectation = float(named["e-value"])
    level, ambiguous = sequences[named["plain_peptide"].replace("I", "L")]
    return dict(
        fraction=22,
        scan=34238,
        winner=named["plain_peptide"],
        proteins=sorted(protein_ids(named)),
        modified=named["modified_peptide"],
        matched_ions=int(named["ions_matched"]),
        expectation=expectation,
        spectrum_q=spectrum_q[expectation],
        peptide_q=1.0 if ambiguous else peptide_q[level],
        calculated_candidate_neutral=peptide_mass(ENDING),
        conditional_share=flank_shares(survey, peptide_mass(ENDING), 5),
        selected_mz=survey["reported_mz"],
        isolation_center_mz=survey["isolation_center"],
        survey_reference=survey["parent_ref"],
        survey_peaks=survey["parent_peaks"],
        raw_reporters=survey["reporters"],
    )


def run(archive, work, comet, template, database, workers, adaptive=False):
    for kind, file in (("comet", comet), ("params", template), ("database", database)):
        if checksum(file) != FROZEN[kind]:
            raise ValueError("Changed frozen " + kind)
    parameters = offset_params(template.read_text(), database.resolve())
    work.mkdir(exist_ok=True, parents=True)
    # Start by recovering the named RAW scan. All q-values are still calculated
    # only after all 24 fractions have completed, in numeric fraction order.
    pending = [22] + [n for n in range(1, 25) if n != 22]
    with ThreadPoolExecutor(workers) as pool:
        while pending:
            count = workers
            if adaptive:
                meminfo = Path("/proc/meminfo").read_text()
                free_kib = int(re.search(r"(?m)^MemAvailable:\s+(\d+)", meminfo).group(1))
                count = min(workers, max(0, (free_kib - 1_500_000) // 1_100_000))
                if count == 0:
                    time.sleep(15)
                    continue
            group, pending = pending[:count], pending[count:]
            list(pool.map(lambda n: search_fraction(n, archive, work, comet, parameters), group))
    directories = [work / f"fraction{n}" for n in range(1, 25)]
    project = Path(__file__).resolve().parents[1]
    original = json.loads((project / "results/myc_mclean_tmt_24h.json").read_bytes())["peptides"]
    regions = {
        r["sequence"]: {"region": "cleavage_ending" if r["sequence"] == ENDING else "distal"}
        for r in original
    }
    extended = json.loads((project / "results/myc_raw_cleavage_panel.json").read_bytes())["peptides"]
    regions.update({r["sequence"]: r for r in extended})
    outcome = pooled_audit(directories, set(regions), random_only=True, regions=regions)
    outcome["calibration_selection"] = "previously hash-selected random MS2 only"
    outcome["registered_parameters_sha256"] = FROZEN["params"]
    outcome["named_source_acquisition"] = named_acquisition(directories)
    return outcome


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "comet", "template", "database", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    cli.add_argument(
        "--adaptive-memory", action="store_true", help="Limit Linux search concurrency using available memory"
    )
    args = cli.parse_args()
    report = run(
        args.archive.resolve(),
        args.work.resolve(),
        args.comet.resolve(),
        args.template.resolve(),
        args.database.resolve(),
        args.workers,
        args.adaptive_memory,
    )
    pending = args.output.with_suffix(".pending")
    pending.write_bytes(
        gzip.compress(
            (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0
        )
    )
    pending.replace(args.output)
