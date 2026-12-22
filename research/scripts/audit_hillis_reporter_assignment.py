"""Test Hillis treatment-channel labels on disjoint phosphotyrosine peptide measurements."""
import argparse
from collections import defaultdict
import gzip
import io
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment

from extract_myc_raw_spectra import REPORTER_MZ, arrays, reporter_levels
from search_myc_raw_fraction import checksum

CHANNELS = list(REPORTER_MZ)[:11]
WANTED = ("DMSO", "24h EGF")


def centered_log(vector):
    logs = np.log2(vector)
    centered = logs - np.median(logs, axis=1, keepdims=True)
    return centered - np.median(centered, axis=0, keepdims=True)


def optimal(source, raw, names):
    # A channel can label at most one condition. A bridge or an omitted
    # condition can remain unmatched in this rectangular assignment.
    cost = np.mean(np.abs(centered_log(source)[:, :, None] - centered_log(raw)[:, None, :]), axis=0)
    rows, cols = linear_sum_assignment(cost)
    best = float(cost[rows, cols].sum())
    margins = {}
    for label in WANTED:
        row = names.index(label)
        alternative = cost.copy()
        alternative[row, cols[row]] = np.inf
        i, j = linear_sum_assignment(alternative)
        margins[label] = float(alternative[i, j].sum() - best)
    return dict(map={names[i]: CHANNELS[j] for i, j in zip(rows, cols)}, total_cost=best,
                assigned_MAE={names[i]: float(cost[i, j]) for i, j in zip(rows, cols)},
                required_label_runner_up_margin=margins)


def assign_channels(site_names, source, raw, names):
    if len(set(site_names)) != len(site_names) or not all(n in names for n in WANTED):
        raise ValueError("Invalid names or required contrast")
    order = np.argsort(site_names)
    source, raw = np.asarray(source)[order], np.asarray(raw)[order]
    fit, hold = np.arange(0, len(order), 2), np.arange(1, len(order), 2)
    report = dict(fit_sites=[site_names[order[i]] for i in fit], holdout_sites=[site_names[order[i]] for i in hold])
    if min(len(fit), len(hold)) < 4:
        return dict(report, accepted=False, reason="Fewer than four complete site anchors in each set")
    if raw.shape != (len(site_names), 11) or source.shape != (len(site_names), len(names)):
        raise ValueError("Channel or site count disagreement")
    if not all(np.all(np.isfinite(v) & (v > 0)) for v in (source, raw)):
        raise ValueError("Reporter assignment requires positive finite observations")
    report["fit"] = optimal(source[fit], raw[fit], names)
    report["holdout"] = optimal(source[hold], raw[hold], names)
    report["leave_one_fit_site_out"] = {}
    checks = [report["fit"], report["holdout"]]
    for i in fit:
        subset = fit[fit != i]
        omitted = optimal(source[subset], raw[subset], names)
        checks.append(omitted)
        report["leave_one_fit_site_out"][site_names[order[i]]] = {label: omitted["map"][label] for label in WANTED}
    report["accepted"] = all(row["map"][label] == report["fit"]["map"][label] and
                             row["required_label_runner_up_margin"][label] > 1e-10
                             for row in checks for label in WANTED)
    return report


def site_for_peptide(peptide, gene, start):
    sequence = peptide.findtext("{*}PeptideSequence", "")
    positions = [int(m.get("location")) for m in peptide.findall("{*}Modification")
                 if abs(float(m.get("monoisotopicMassDelta")) - 79.966331) < 1e-4]
    if len(positions) != 1 or not 1 <= positions[0] <= len(sequence) or sequence[positions[0] - 1] != "Y":
        return None
    return f"{gene}_{start + positions[0] - 1}"


def submitted_psm_admissible(psm):
    if psm.get("rank") != "1" or psm.get("passThreshold") != "true":
        return False
    score = next((float(p.get("value")) for p in psm.findall("{*}cvParam") if p.get("name") == "Mascot:score"), 0)
    assigned = float(psm.get("experimentalMassToCharge"))
    calculated = float(psm.get("calculatedMassToCharge"))
    return score >= 15 and abs(assigned - calculated) <= 10e-6 * calculated


def site_scans(mzid, sites):
    with gzip.open(mzid) as stream:
        root = ET.parse(stream)
    proteins = {}
    for protein in root.iterfind(".//{*}DBSequence"):
        desc = next((p.get("value", "") for p in protein.findall("{*}cvParam")
                     if p.get("accession") == "MS:1001088"), "")
        symbol = re.search(r"\bGN=([^ ]+)", desc)
        accession = protein.get("accession")
        if symbol and "-" not in accession and not accession.lower().startswith(("rev", "decoy")):
            proteins[protein.get("id")] = symbol.group(1)
    peptides = {r.get("id"): r for r in root.iterfind(".//{*}Peptide")}
    evidence = {}
    for group in root.iterfind(".//{*}PeptideEvidence"):
        gene = proteins.get(group.get("dBSequence_ref"))
        site = site_for_peptide(peptides[group.get("peptide_ref")], gene, int(group.get("start", 0))) if gene else None
        evidence[group.get("id")] = site if group.get("isDecoy", "false") == "false" else None
    found = defaultdict(set)
    for spectrum in root.iterfind(".//{*}SpectrumIdentificationResult"):
        scan = int(spectrum.get("spectrumID").removeprefix("scan="))
        nominees = found[scan]
        for psm in spectrum.findall("{*}SpectrumIdentificationItem"):
            if submitted_psm_admissible(psm):
                nominees.update(evidence[node.get("peptideEvidence_ref")] for node in psm.findall("{*}PeptideEvidenceRef"))
    return {scan: next(iter(nominees)) for scan, nominees in found.items()
            if len(nominees) == 1 and nominees.issubset(sites)}


def table(source):
    with ZipFile(source) as outer:
        original = outer.read("04_Figure_4/A/00_pY_peptides_edit.xlsx")
    with ZipFile(io.BytesIO(original)) as book:
        strings = ["".join(item.itertext()) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        xml = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = []
    for row in xml.iterfind(".//{*}row"):
        entries = {}
        # Missing Excel observations may have no cell element at all.
        for cell in row.findall("{*}c"):
            address = re.match(r"[A-Z]+", cell.get("r")).group()
            value = cell.findtext("{*}v", "")
            entries[address] = strings[int(value)] if value and cell.get("t") == "s" else value
        cells.append(entries)
    headers = cells[0]
    observations = {r["A"]: {headers[col]: float(value) for col, value in r.items()
                             if col != "A" and col in headers and re.fullmatch(r"[-+\d.eE]+", str(value))}
                    for r in cells[1:]}
    return list(headers.values())[1:], observations


def evaluate(root, letter, headers, observations):
    labels = [name for name in headers if name.endswith("_" + letter)]
    names = [name.removesuffix("_" + letter) for name in labels]
    mzid = root / f"20210428_Toker_{letter}_pY.mzid.gz"
    mzml = root / f"20210428_Toker_{letter}_pY.mzML"
    scan_sites = site_scans(mzid, set(observations))
    sums = defaultdict(lambda: np.zeros(len(CHANNELS)))
    complete_scans = defaultdict(list)
    for _, spectrum in ET.iterparse(mzml, events=("end",)):
        if not spectrum.tag.endswith("}spectrum"):
            continue
        scan = int(spectrum.get("id").removeprefix("scan="))
        if scan in scan_sites:
            levels = reporter_levels(*arrays(spectrum))
            values = np.array([levels[c] for c in CHANNELS])
            if np.all(values > 0) and values.sum() >= 1500:
                site = scan_sites[scan]
                sums[site] += values
                complete_scans[site].append(scan)
        spectrum.clear()
    eligible = [s for s in sorted(sums) if all(observations[s].get(k, 0) > 0 for k in labels)]
    fit = assign_channels(eligible, [[observations[s][k] for k in labels] for s in eligible],
                          [sums[s].tolist() for s in eligible], names)
    return dict(mzid_sha256=checksum(mzid), mzml_sha256=checksum(mzml), site_psms=len(scan_sites),
                complete_reporter_scans=dict(complete_scans), assignment=fit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    workbook = args.source / "figure4.zip"
    headers, observations = table(workbook)
    audit = dict(workbook_archive_sha256=checksum(workbook), panel_sites=sorted(observations), multiplexes={})
    for letter in "ABCD":
        audit["multiplexes"][letter] = evaluate(args.source, letter, headers, observations)
    stage = args.output.with_suffix(".pending")
    stage.write_text(json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n")
    stage.replace(args.output)
