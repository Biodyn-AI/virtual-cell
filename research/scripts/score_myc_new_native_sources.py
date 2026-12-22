"""Search newly reporter-linked acquisitions and calibrate them with independently selected random spectra."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess

from extract_myc_raw_spectra import peptide_mass
from score_myc_raw_spectra import (
    competition,
    flank_shares,
    is_decoy,
    panel_identity,
    protein_ids,
    read_comet,
    sequence_competition,
)
from search_myc_random_offset import offset_params
from search_myc_raw_fraction import checksum, FROZEN, relocate_database


def score_new(background, winners, nominations):
    records = list(background)
    records.extend((r["plain_peptide"], float(r["e-value"]), is_decoy(r)) for r in winners.values())
    spectrum_q = competition((score, decoy) for _, score, decoy in records)
    sequences, peptide_q = sequence_competition(records)
    rows = []
    for (fraction, scan), labels in sorted(nominations.items()):
        found = winners.get((fraction, scan))
        for label in labels:
            row = dict(label, fraction=fraction, scan=scan, qualified_named_MYC=False)
            if found:
                expected = float(found["e-value"])
                seq = found["plain_peptide"]
                value, ambiguous = sequences[seq.replace("I", "L")]
                proteins = sorted(protein_ids(found))
                row.update(
                    winner=seq,
                    modified=found["modified_peptide"],
                    expectation=expected,
                    matched_ions=int(found["ions_matched"]),
                    xcorr=float(found["xcorr"]),
                    proteins=proteins,
                    spectrum_q=spectrum_q[expected],
                    peptide_q=1.0 if ambiguous else peptide_q[value],
                )
                if "calc_neutral_mass" in found and label.get("charge", 0) > 0:
                    row["winner_calc_neutral_mass"] = float(found["calc_neutral_mass"])
                    survey = dict(
                        parent_peaks=label["parent_peaks"],
                        isolation_center=label["isolation_center"],
                        lower=label["lower_offset"],
                        upper=label["upper_offset"],
                    )
                    row["winner_parent_share"] = flank_shares(
                        survey, row["winner_calc_neutral_mass"], label["charge"]
                    )
                row["qualified_named_MYC"] = (
                    panel_identity(seq, {label["sequence"]}) is not None
                    and not is_decoy(found)
                    and int(found["protein_count"]) == 1
                    and len(proteins) == 1
                    and proteins[0].split("|")[:2] == ["sp", "P01106"]
                    and row["matched_ions"] >= 4
                    and row["spectrum_q"] <= 0.01
                    and row["peptide_q"] <= 0.01
                )
            rows.append(row)
    return rows


def calibrators(archive, scores):
    controls = []
    for n in range(1, 25):
        fraction = f"fraction{n}"
        with gzip.open(archive / fraction / "reporter-scans.jsonl.gz", "rt") as handle:
            random = {r["scan"] for r in map(json.loads, handle) if r["random_control"]}
        for scan, hit in read_comet(scores / fraction / "selected.txt").items():
            if scan in random:
                controls.append((hit["plain_peptide"], float(hit["e-value"]), is_decoy(hit)))
    return controls


def examine(archive, named, database, output):
    comet = archive / "comet"
    template = archive / "comet.params"
    for key, path in (("database", database), ("comet", comet), ("params", template)):
        if checksum(path) != FROZEN[key]:
            raise ValueError("Changed registered " + key)
    nominations = {}
    fractions = []
    for f in sorted(named.glob("fraction*")):
        n = int(f.name.removeprefix("fraction"))
        info = json.loads((f / "native-sources.json").read_bytes())
        if info["raw_sha256"] != json.loads((archive / f.name / "source.json").read_bytes())["sha256"]:
            raise ValueError("The selected native source differs from the original")
        with gzip.open(f / "reporter-scans.jsonl.gz", "rt") as handle:
            physical = {r["scan"]: r for r in map(json.loads, handle)}
        if set(physical) != {m["scan"] for m in info["matches"]}:
            raise ValueError("Missing or extraneous named acquisition")
        for match in info["matches"]:
            event = physical[match["scan"]]
            if (
                event["charge"] != match["charge"]
                or abs(event["reported_mz"] - match["recorded_mz"]) > 0.00015
            ):
                raise ValueError("Independent native/tandem precursor disagreement")
            if any(
                abs(event["reporters"][c] - v) > 1e-6 * max(v, 1)
                for c, v in match["raw_reporters"].items()
            ):
                raise ValueError("Independent direct centroid reporter disagreement")
            row = dict(
                match,
                parent_ref=event["parent_ref"],
                parent_peaks=event["parent_peaks"],
                isolation_center=event["isolation_center"],
                lower_offset=event["lower"],
                upper_offset=event["upper"],
                originally_mass_selected=event["candidate_mass"],
                originally_random=event["random_control"],
            )
            z = event["charge"]
            row["conditional_source_isotope_share"] = (
                flank_shares(event, peptide_mass(match["sequence"]), z) if z > 0 else None
            )
            nominations.setdefault((n, match["scan"]), []).append(row)
        fractions.append((n, f))
    receipt = dict(
        source_fractions=[n for n, _ in fractions],
        target_decoy_database_sha256=FROZEN["database"],
        settings={},
    )
    for name, background, parameters in (
        ("registered", archive, relocate_database(template.read_text(), database.resolve())),
        (
            "negative_isotope",
            archive / "random-offset",
            offset_params(template.read_text(), database.resolve()),
        ),
    ):
        winners = {}
        outputs = {}
        for n, folder in fractions:
            work = folder / name
            work.mkdir(exist_ok=True)
            mgf = work / "selected.mgf"
            source_mgf = folder / "selected.mgf"
            if not mgf.exists():
                shutil.copyfile(source_mgf, mgf)
            if checksum(mgf) != checksum(source_mgf):
                raise ValueError("Named spectrum changed before searching")
            params = work / "comet.params"
            params.write_text(parameters)
            with (work / "comet.log").open("w") as log:
                subprocess.run(
                    [str(comet), "-P" + str(params), str(mgf)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            ranked = work / "selected.txt"
            for scan, row in read_comet(ranked).items():
                winners[n, scan] = row
            outputs[n] = dict(
                mgf_sha256=checksum(mgf), params_sha256=checksum(params), ranked_sha256=checksum(ranked)
            )
        controls = calibrators(archive, background)
        receipt["settings"][name] = dict(
            random_winners=len(controls),
            new_winners=len(winners),
            by_fraction=outputs,
            observations=score_new(controls, winners, nominations),
        )
    stage = output.with_suffix(".pending")
    stage.write_bytes(
        gzip.compress(
            (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(), mtime=0
        )
    )
    stage.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "named", "database", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    examine(args.archive, args.named, args.database, args.output)
