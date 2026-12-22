"""Calibrate four reporter-blind Hillis whole-proteome searches and recover submitted controls."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from audit_hillis_reporter_assignment import submitted_psm_admissible
from extract_myc_raw_spectra import ISOTOPE
from score_myc_raw_spectra import competition, is_decoy, protein_ids, read_comet, sequence_competition
from search_myc_raw_fraction import checksum


def score_winners(winners):
    records = [(row["plain_peptide"], float(row["e-value"]), is_decoy(row)) for row in winners.values()]
    spectrum_q = competition((score, decoy) for _, score, decoy in records)
    peptides, peptide_q = sequence_competition(records)
    passed = {}
    myc_winners = []
    counts = {plex: Counter() for plex in "ABCD"}
    for (plex, scan), row in sorted(winners.items()):
        decoy = is_decoy(row)
        counts[plex]["winners"] += 1
        counts[plex]["decoys" if decoy else "targets"] += 1
        expectation = float(row["e-value"])
        sequence = row["plain_peptide"]
        best, ambiguous = peptides[sequence.replace("I", "L")]
        sq, pq = spectrum_q[expectation], 1.0 if ambiguous else peptide_q[best]
        if sq <= 0.01:
            counts[plex]["spectrum_q01_decoys" if decoy else "spectrum_q01_targets"] += 1
        proteins = protein_ids(row)
        ions = int(row["ions_matched"])
        qualifies = not decoy and sq <= 0.01 and pq <= 0.01 and ions >= 4
        if qualifies:
            passed[plex, scan] = sequence
            counts[plex]["joint_q01_minimum_ions"] += 1
        if "sp|P01106|MYC_HUMAN" not in proteins:
            continue
        calc = float(row["calc_neutral_mass"])
        delta = float(row["exp_neutral_mass"]) - calc
        offset = min((-1, 0, 1, 2, 3), key=lambda index: abs(delta - index * ISOTOPE))
        myc_winners.append(dict(plex=plex, scan=scan, sequence=sequence, modified=row["modified_peptide"],
                                proteins=sorted(proteins), spectrum_q=sq, peptide_q=pq, matched_ions=ions,
                                expectation=expectation, xcorr=float(row["xcorr"]), charge=int(row["charge"]),
                                isotope_offset=offset, residual_ppm=(delta - offset * ISOTOPE) / calc * 1e6,
                                sequence_qualified=qualifies and len(proteins) == 1 and int(row["protein_count"]) == 1))
    return dict(spectrum_winners=len(winners), by_plex=counts,
                target_spectrum_winners=sum(not decoy for _, _, decoy in records),
                peptide_sequence_winners=len(peptides), peptide_decoys=sum(decoy for _, decoy in peptides.values()),
                MYC_winners=myc_winners), passed


def acquisition_headers(mgf):
    headers = []
    with mgf.open() as stream:
        for line in stream:
            if line.startswith("BEGIN IONS"):
                scan = seconds = mz = None
                charge = 0
            elif line.startswith("SCANS="):
                scan = int(line.split("=")[1])
            elif line.startswith("RTINSECONDS="):
                seconds = float(line.split("=")[1])
            elif line.startswith("PEPMASS="):
                mz = float(line.split("=")[1])
            elif line.startswith("CHARGE="):
                charge = int(line.split("=")[1].strip().strip("+"))
            elif line.startswith("END IONS"):
                headers.append((seconds, scan, mz, charge))
    return sorted(headers)


def submitted_controls(path):
    with gzip.open(path) as source:
        xml = ET.parse(source)
    peptides = {p.get("id"): p.findtext("{*}PeptideSequence") for p in xml.iterfind(".//{*}Peptide")}
    proteins = {p.get("id"): p.get("accession") for p in xml.iterfind(".//{*}DBSequence")}
    evidence = {p.get("id"): (p.get("isDecoy", "false") == "false", proteins[p.get("dBSequence_ref")])
                for p in xml.iterfind(".//{*}PeptideEvidence")}
    controls = []
    for spectrum in xml.iterfind(".//{*}SpectrumIdentificationResult"):
        # The export renumbers its scans. Its experimentally measured retention times are in minutes.
        retention = float(spectrum.find("./{*}cvParam[@accession='MS:1000894']").get("value")) * 60
        for psm in spectrum.findall("{*}SpectrumIdentificationItem"):
            if not submitted_psm_admissible(psm):
                continue
            ids = [evidence[e.get("peptideEvidence_ref")] for e in psm.findall("{*}PeptideEvidenceRef")]
            if ids and all(forward and acc != "P01106" for forward, acc in ids):
                controls.append((retention, float(psm.get("experimentalMassToCharge")),
                                 int(psm.get("chargeState")), peptides[psm.get("peptide_ref")]))
    return controls


def link_submitted(submitted, acquisition):
    times = [s[0] for s in acquisition]
    linked = defaultdict(set)
    for seconds, mz, charge, sequence in submitted:
        lo, hi = bisect_left(times, seconds - 0.20), bisect_right(times, seconds + 0.20)
        candidates = [scan for _, scan, recorded, z in acquisition[lo:hi]
                      if charge == z and abs(recorded - mz) <= mz * 10e-6]
        if len(candidates) == 1:
            linked[candidates[0]].add(sequence.replace("I", "L"))
    return dict(linked)


def verify_source(raw, readback):
    original = json.loads(readback.read_bytes())
    size, digest = raw.stat().st_size, checksum(raw)
    if original["bytes"] != size or original["sha256"] != digest:
        raise ValueError(f"Independent readback differs for {raw.name}")
    return dict(raw_bytes=size, raw_sha256=digest, independent_readback=original)


def evaluate(folder, deposit_hashes):
    winners = {}
    searches = {}
    deposited = {}
    for plex in "ABCD":
        root = folder / plex
        counts = json.loads((root / "counts.json").read_bytes())
        if "Search end:" not in (root / "search.log").read_text():
            raise ValueError(f"Incomplete Comet search for {plex}")
        src = folder / f"20210428_Toker_{plex}_sup.mzid.gz"
        if checksum(src) != deposit_hashes[src.name]:
            raise ValueError(f"Changed deposited controls for {plex}")
        full = acquisition_headers(root / "masked.mgf")
        unique = {r[1] for r in full}
        if len(unique) != len(full) or len(full) != counts["MS2"] or len(full) != counts["written"]:
            raise ValueError(f"Incomplete source scan coverage for {plex}")
        candidate = read_comet(root / "masked.txt")
        if not set(candidate).issubset(unique):
            raise ValueError(f"Search returned unknown source scans for {plex}")
        winners.update({(plex, scan): row for scan, row in candidate.items()})
        submitted = submitted_controls(src)
        deposited[plex] = link_submitted(submitted, full)
        identity = verify_source(folder / f"{plex}.raw", folder / f"{plex}.readback.json")
        searches[plex] = dict(**identity, deposited_rows=len(submitted), native_scans=counts, file_sha256={
                                  f: checksum(root / f) for f in ("masked.mgf", "masked.txt", "hillis.params", "counts.json")})
    summary, passed = score_winners(winners)
    for plex, linked in deposited.items():
        eligible = {scan: next(iter(seq)) for scan, seq in linked.items() if len(seq) == 1}
        agreement = {scan for scan, seq in eligible.items() if (plex, scan) in winners
                     and winners[plex, scan]["plain_peptide"].replace("I", "L") == seq}
        searches[plex].update(deposited_native_links=len(eligible), submitted_top_sequence_recovered=len(agreement),
                              submitted_sequence_recovered_with_dual_q_and_ions=sum((plex, k) in passed for k in agreement))
    return dict(searches=searches, **summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prior = Path(__file__).resolve().parents[1] / "results/myc_assay_contexts.json"
    archive = json.loads(prior.read_bytes())
    hashes = next(value for value in archive.values() if isinstance(value, dict)
                  and isinstance(value.get("20210428_Toker_A_sup.mzid.gz"), str))
    receipt = evaluate(args.folder, hashes)
    encoded = json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(encoded, mtime=0))
