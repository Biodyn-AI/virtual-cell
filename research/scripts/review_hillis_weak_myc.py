"""Diagnose the three recurrent masked spectra without inspecting reporter intensities."""
import argparse
import csv
import gzip
import json
from math import sqrt
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

from extract_myc_raw_spectra import ISOTOPE, PROTON, RESIDUES
from score_hillis_native_myc import acquisition_headers, link_submitted, score_winners, submitted_controls
from score_myc_raw_spectra import protein_ids, read_comet
from search_myc_raw_fraction import FROZEN, checksum

RESULTS = Path(__file__).resolve().parents[1] / "results"


def adjusted_ppm(hit):
    calculated = float(hit["calc_neutral_mass"])
    difference = float(hit["exp_neutral_mass"]) - calculated
    nearest = min((-1, 0, 1, 2, 3), key=lambda n: abs(difference - n * ISOTOPE))
    return (difference - nearest * ISOTOPE) / calculated * 1e6


def residual_rank(observed, controls):
    if not controls:
        return {"controls": 0}
    center = median(controls)
    count = sum(abs(ppm - center) >= abs(observed - center) for ppm in controls)
    return dict(controls=len(controls), median_ppm=center, range_ppm=[min(controls), max(controls)],
                two_sided_rank=(1 + count) / (1 + len(controls)))


def search_parameters(base, model):
    settings = {"num_output_lines": "10"}
    if model != "primary":
        # A physically acetylated protein N-terminus cannot carry the fixed N-terminal TMT tag.
        settings.update(variable_mod03="0.984016 NQ 0 2 -1 0 0 0.0",
                        variable_mod04="-187.152367 ^ 0 1 -1 0 0 0.0")
    if model == "semi":
        settings["num_enzyme_termini"] = "1"
    for key, value in settings.items():
        base, count = re.subn(rf"^{key}\s*=.*$", f"{key} = {value}", base, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Missing or duplicate parameter {key}")
    return base


def scan_block(path, scan):
    block = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("BEGIN IONS"):
                block = []
            block.append(line)
            if line.startswith("END IONS") and f"SCANS={scan}\n" in block:
                return "".join(block)
    raise ValueError("Missing nominated physical spectrum")


def ions(sequence, deamidated=None):
    parts = [RESIDUES[aa] + (229.162932 if aa == "K" else 0) for aa in sequence]
    if deamidated is not None:
        if sequence[deamidated] != "N":
            raise ValueError("Expected asparagine at the candidate site")
        parts[deamidated] += .984016
    masses = {}
    for n in range(1, len(sequence)):
        masses[f"b{n}"] = 229.162932 + PROTON + sum(parts[:n])
        masses[f"y{n}"] = 18.010565 + PROTON + sum(parts[-n:])
    return {key: value for key, value in masses.items() if value >= 150}


def fragments(peaks, expected, ppm):
    return {ion: max((signal for mz, signal in peaks if abs(mz - target) <= target * ppm * 1e-6), default=0)
            for ion, target in expected.items()}


def compare_reference(candidate, reference):
    def peaks(block):
        return [tuple(map(float, line.split())) for line in block.splitlines() if line and line[0].isdigit()]
    measured, unmodified = peaks(candidate), peaks(reference)
    myc, gapdh, native = ions("VLRQISNNR"), ions("VIPELNGK", 5), ions("VIPELNGK")
    comparisons = {}
    for ppm in (10, 20):
        refs = fragments(unmodified, native, ppm)
        observed = fragments(measured, gapdh, ppm)
        rival = fragments(measured, myc, ppm)
        def exclusive(pattern, values, other):
            return [ion for ion, mz in pattern.items() if values[ion] > 0 and
                    all(abs(mz - m) > (mz+m) * ppm * 1e-6 for m in other.values())]
        # Compare chemically corresponding N- and C-terminal series across the two modification states.
        scale = sqrt(sum(refs.values()) * sum(observed.values()))
        cosine = sum(sqrt(value * refs[key]) for key, value in observed.items()) / scale if scale else None
        comparisons[ppm] = dict(exclusive_GAPDH=exclusive(gapdh, observed, myc),
                                exclusive_MYC=exclusive(myc, rival, gapdh), reference_cosine=cosine,
                                reference_intensities=refs, GAPDH_intensities=observed, MYC_intensities=rival)
    return comparisons


def analyze(folder):
    source = RESULTS / "hillis_native_masked_sequence_receipt.json.gz"
    sealed = json.loads(gzip.decompress(source.read_bytes()))
    if checksum(folder / "comet") != FROZEN["comet"] or checksum(folder / "human.fasta") != FROZEN["database"]:
        raise ValueError("Changed search references")
    winners = {}
    for plex in "ABCD":
        for filename, signature in sealed["searches"][plex]["file_sha256"].items():
            if checksum(folder / plex / filename) != signature:
                raise ValueError("Changed discovery inputs")
        winners.update({(plex, scan): r for scan, r in read_comet(folder / plex / "masked.txt").items()})
    judged, passing = score_winners(winners)
    if judged["MYC_winners"] != sealed["MYC_winners"]:
        raise ValueError("Changed primary sequence nominations")
    candidates = [row for row in judged["MYC_winners"] if row["sequence"] == "VLRQISNNR"]
    records, spectra = {}, []
    for row in candidates:
        plex, scan = row["plex"], row["scan"]
        mgf = folder / plex / "masked.mgf"
        headers = acquisition_headers(mgf)
        by_scan = {n: (t, mz, z) for t, n, mz, z in headers}
        t0, mz0, z0 = by_scan[scan]
        controls = []
        for (p, n), sequence in passing.items():
            if p != plex:
                continue
            hit = winners[p, n]
            if len(protein_ids(hit)) != 1 or int(hit["protein_count"]) != 1:
                continue
            if not re.fullmatch(r"[A-Z-]\." + sequence + r"\.[A-Z-]", hit["modified_peptide"]):
                continue
            t, mz, charge = by_scan[n]
            if charge == z0:
                controls.append((abs(t-t0), abs(mz-mz0), adjusted_ppm(hit)))
        matched = link_submitted(submitted_controls(folder / f"20210428_Toker_{plex}_sup.mzid.gz"), headers)
        records[plex] = dict(scan=scan, seconds=t0, mz=mz0, charge=z0,
            compatible_submitted_control_sequences=sorted(matched.get(scan, set())),
            local_controls={f"{seconds}s_{mass}mz": residual_rank(row["residual_ppm"],
                [ppm for dt, dm, ppm in controls if dt <= seconds and dm <= mass])
                for seconds, mass in ((120, 100), (300, 200))})
        block = scan_block(mgf, scan)
        spectra.append(block)
        # The accepted unmodified charge-two GAPDH reference is selected without comparing fragment intensities.
        reference = [n for (p, n), seq in passing.items() if p == plex and seq == "VIPELNGK" and
                     by_scan[n][2] == z0 and winners[p,n]["modified_peptide"] == "K.VIPELNGK.L" and
                     protein_ids(winners[p,n]) == {"sp|P04406|G3P_HUMAN"} and int(winners[p,n]["protein_count"]) == 1]
        if reference:
            strongest = min(reference, key=lambda n: (float(winners[plex,n]["e-value"]), n))
            records[plex]["native_GAPDH_reference"] = dict(scan=strongest, seconds=by_scan[strongest][0],
                accepted_scans=sorted(reference), fragments=compare_reference(block, scan_block(mgf, strongest)))
    if len({r["scan"] for r in records.values()}) != len(spectra):
        raise ValueError("Overlapping original scan numbers")
    base = (folder / "A/hillis.params").read_text()
    search = {}
    with tempfile.TemporaryDirectory(dir=folder) as work:
        for model in ("primary", "modified", "semi"):
            path = Path(work) / model
            path.mkdir()
            (path / "target.mgf").write_text("".join(spectra))
            (path / "search.params").write_text(search_parameters(base, model))
            log = subprocess.run([str(folder / "comet"), "-Psearch.params", "target.mgf"], cwd=path,
                                 capture_output=True, text=True, check=True)
            if "Search end:" not in log.stdout:
                raise ValueError("Incomplete alternative search")
            with (path / "target.txt").open() as stream:
                next(stream)
                search[model] = list(csv.DictReader(stream, delimiter="\t"))
    return dict(primary_sha256=checksum(source), local=records, ranked=search)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    encoded = json.dumps(analyze(args.source.resolve()), sort_keys=True, allow_nan=False).encode()
    (RESULTS / "hillis_weak_myc_diagnosis.json.gz").write_bytes(gzip.compress(encoded, mtime=0))
