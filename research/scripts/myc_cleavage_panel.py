"""Enumerate prospective tryptic MYC peptides around the canonical calpain cleavage site."""

import argparse
import hashlib
import json
from pathlib import Path

from extract_myc_raw_spectra import peptide_mass, PROTON, RESIDUES
from bisect import bisect_left, bisect_right


def eligible_peptides(sequence, cleavage, excluded):
    boundaries = {0, len(sequence)}
    boundaries.update(
        i + 1
        for i, residue in enumerate(sequence)
        if residue in "KR" and (i + 1 == len(sequence) or sequence[i + 1] != "P")
    )
    cuts = sorted(boundaries)
    panel = []
    for index, left in enumerate(cuts):
        if left >= cleavage:
            break
        for missed, right in enumerate(cuts[index + 1 : index + 4]):
            peptide = sequence[left:right]
            region = (
                "cleavage_spanning"
                if right > cleavage
                else "cleavage_ending" if right == cleavage else "upstream"
            )
            if missed > 1 and region != "cleavage_spanning":
                continue
            if (
                not 7 <= len(peptide) <= 30
                or not 600 <= peptide_mass(peptide) + PROTON <= 5000
                or peptide in excluded
            ):
                continue
            panel.append(
                dict(sequence=peptide, first=left + 1, last=right, region=region, missed_cleavages=missed)
            )
    return panel


def inspect_junction(sequence, first, cleavage, charge, modifications, peaks):
    """Match independent centroid evidence across and adjacent to the cleavage junction."""
    masses = [RESIDUES[aa] + (304.207146 if aa == "K" else 0.0) for aa in sequence]
    for entry in modifications.split(","):
        if not entry:
            continue
        fields = entry.split("_")
        if fields[1] == "V":
            masses[int(fields[0]) - 1] += float(fields[2])
    observed = sorted(mz for mz, intensity in peaks if intensity > 0 and mz >= 150)
    matches = []
    last = first + len(sequence) - 1
    for split in range(1, len(sequence)):
        ions = (
            ("b", split, first, first + split - 1, 304.207146 + sum(masses[:split])),
            ("y", len(sequence) - split, first + split, last, 18.010565 + sum(masses[split:])),
        )
        for series, n, left, right, neutral in ions:
            for z in range(1, min(2, charge) + 1):
                expected = neutral / z + PROTON
                tol = min(0.025, expected * 10e-6)
                lo, hi = bisect_left(observed, expected - tol), bisect_right(observed, expected + tol)
                if lo == hi:
                    continue
                mz = min(observed[lo:hi], key=lambda value: abs(value - expected))
                matches.append(
                    dict(
                        ion=f"{series}{n}+{z}",
                        first=left,
                        last=right,
                        centroid=mz,
                        ppm=(mz - expected) / expected * 1e6,
                    )
                )
    across = [m["ion"] for m in matches if m["first"] <= cleavage < m["last"]]
    adjacent = [m["ion"] for m in matches if m["last"] == cleavage or m["first"] == cleavage + 1]
    return dict(
        crossing_ions=across,
        boundary_ions=adjacent,
        junction_supported=bool(across and adjacent),
        matches=matches,
    )


def selected_fragments(file, wanted):
    """Read only requested spectrum IDs from the signed retained MGF."""
    spectra = {}
    current = None
    with file.open() as source:
        for line in source:
            if line.startswith("SCANS="):
                scan = int(line[6:])
                current = scan if scan in wanted else None
                if current is not None:
                    spectra[current] = []
            elif line.startswith("END IONS"):
                current = None
            elif current is not None and line[0].isdigit():
                mz, intensity = line.split()
                spectra[current].append((float(mz), float(intensity)))
    if set(spectra) != wanted:
        raise ValueError("Missing registered junction spectrum from archived MGF")
    return spectra


def build(database, original):
    proteins = {}
    for line in database.read_text().splitlines():
        if line.startswith(">"):
            identifier = line[1:].split()[0]
            proteins[identifier] = []
        else:
            proteins[identifier].append(line.strip())
    proteins = {identifier: "".join(parts) for identifier, parts in proteins.items()}
    canonical = "sp|P01106|MYC_HUMAN"
    seq = proteins[canonical]
    cleavage = seq.index("PLVLKRC") + 5
    if cleavage != 313:
        raise ValueError("Deposited MYC cleavage locus changed")
    candidates = eligible_peptides(seq, cleavage, original)
    entries = []
    for peptide in candidates:
        normalized = peptide["sequence"].replace("I", "L")
        matches = [
            identifier for identifier, protein in proteins.items() if normalized in protein.replace("I", "L")
        ]
        if matches == [canonical]:
            entries.append(peptide)
    return dict(
        canonical=canonical,
        cleavage=cleavage,
        sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
        database_sha256=hashlib.sha256(database.read_bytes()).hexdigest(),
        peptides=entries,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("database", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    public = json.loads(
        (Path(__file__).resolve().parents[1] / "results/myc_mclean_tmt_24h.json").read_bytes()
    )
    panel = build(args.database, {row["sequence"] for row in public["peptides"]})
    if panel["database_sha256"] != public["files"]["database"]["sha256"]:
        raise ValueError("Changed original database")
    args.output.write_text(json.dumps(panel, indent=2) + "\n")
