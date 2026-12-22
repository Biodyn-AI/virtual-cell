"""Transfer an independent-plex EGFR phosphotyrosine dose curve using one measured anchor."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.protein_response_surface import capped_dose_response

from erk_protein_multitask import paired_dose_changes


def score_site(observations):
    folds = {}
    anchor = 3.0
    for donor, receiver in (("R1", "R2"), ("R2", "R1")):
        train, target = observations[donor], observations[receiver]
        common = train.keys() & target.keys()
        doses = sorted(common - {anchor, 1, 0})
        if anchor not in common or len(doses) < 3:
            continue
        ramp = capped_dose_response(doses, anchor, target[anchor])
        rows = []
        for dose in doses:
            predictions = {"donor": train[dose], "no_change": 0.0, "target_anchor": target[anchor],
                           "capped_ramp": ramp[dose],
                           "anchored_offset": train[dose] + target[anchor] - train[anchor]}
            rows.append({"dose": dose, "observed": target[dose], "predictions": predictions})
        scores = {"rows": rows, "anchors": {"donor": train[anchor], "receiver": target[anchor]}}
        for key, subset in (("MAE", rows), ("lower_MAE", [r for r in rows if r["dose"] < anchor]),
                            ("higher_MAE", [r for r in rows if r["dose"] > anchor])):
            scores[key] = {k: mean(abs(row["predictions"][k]-row["observed"]) for row in subset)
                           for k in rows[0]["predictions"]} if subset else {}
        folds[f"{donor}_to_{receiver}"] = scores
    return folds


def read_rows(workbook, fasta):
    from openpyxl import load_workbook
    from score_feng_myc_phosphosites import verified_sites
    from score_feng_protein import SOURCE, channel_map, protein_sequences, unique_backbone

    if sha256(workbook.read_bytes()).hexdigest() != SOURCE["dose"] or sha256(fasta.read_bytes()).hexdigest() != SOURCE["fasta"]:
        raise ValueError("Expect the pinned author sequences and dose workbook")
    proteins = protein_sequences(fasta)
    book = load_workbook(workbook, read_only=True, data_only=True)
    targets = []
    try:
        rows = book.worksheets[2].values
        columns = {key: i for i, key in enumerate(next(rows)) if isinstance(key, str)}
        pairs = channel_map(columns, "dose")
        for row in rows:
            if row[columns["UniProt"]] != "P00533":
                continue
            site, peptide, quality = (row[columns[k]] for k in ("Residue", "Peptide", "AScore"))
            if not re.fullmatch(r"Y[0-9]+y", str(site)) or not isinstance(quality, (int, float)) or quality < 19:
                continue
            backbone = unique_backbone(peptide, "P00533", proteins)
            if backbone is None:
                continue
            # Ambiguous primary assignments may label a single residue despite multiple marked sites.
            if len(re.findall(r"[STY]\*", peptide)) != 1:
                continue
            assignments = verified_sites(peptide, "P00533", site, proteins)
            values = {key: row[i] for key, i in columns.items() if key.startswith("EGF_")}
            targets.append({"site": assignments[0], "backbone": backbone, "AScore": quality,
                            "paired": paired_dose_changes(values, pairs)})
    finally:
        book.close()
    return targets


def evaluate(workbook, fasta, plan):
    raw = read_rows(workbook, fasta)
    panels = {}
    for threshold in (60, 19):
        grouped = defaultdict(lambda: defaultdict(list))
        for row in raw:
            if row["AScore"] >= threshold:
                grouped[row["site"]][row["backbone"]].append(row["paired"])
        sites = {}
        for site, backbone_rows in grouped.items():
            per_dose = defaultdict(lambda: {"R1": [], "R2": []})
            for rows in backbone_rows.values():
                pooled = {}
                for label in rows[0]:
                    values = [r[label] for r in rows if r[label] is not None]
                    if values:
                        pooled[label] = median(values)
                if not {"3/R1", "3/R2"} <= pooled.keys():
                    continue
                for dose in [0.03, 0.1, 0.3, 3, 10, 30, 100]:
                    keys = {r: f"{dose:g}/{r}" for r in ("R1", "R2")}
                    if not set(keys.values()) <= pooled.keys():
                        continue
                    for r, key in keys.items():
                        per_dose[dose][r].append(pooled[key])
            observed = {r: {d: median(v[r]) for d, v in per_dose.items()} for r in ("R1", "R2")}
            fold = score_site(observed)
            if fold:
                sites[site] = fold
        panels[threshold] = {"sites": sites, "n": len(sites), "mean_MAE": {}}
        if sites:
            records = [fold for directions in sites.values() for fold in directions.values()]
            panels[threshold]["mean_MAE"] = {k: mean(row["MAE"][k] for row in records) for k in records[0]["MAE"]}
    return {"raw": raw, "thresholds": panels, "source_sha256": sha256(workbook.read_bytes()).hexdigest(),
            "protocol_sha256": sha256(plan.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parents[1]/"docs/EGFR_PROTEIN_MULTITASK_PLAN.md")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.workbook, args.fasta, args.plan), indent=2, sort_keys=True, allow_nan=False))
