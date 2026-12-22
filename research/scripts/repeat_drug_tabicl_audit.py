"""Independently recover fresh visible neighbors and, after release, held targets from source wells."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_drug_data import write_json
from repeat_drug_dose_data import donor_map
from repeat_drug_raw_review import check_selected_wells
from repeat_drug_tabicl_data import OUTER, PANELS


def audit(root, drug, include_centers=False):
    out = drug / "tabicl"
    selected = {}
    if include_centers and not (out / "transfer/seal.json").exists():
        raise ValueError(
            "All prior numeric forecasts must be sealed before auditing central targets"
        )
    for panel in PANELS:
        folder = out / panel
        roster = json.loads((folder / "reserve_roster.json").read_text())
        with np.load(folder / "conventional_inputs.npz") as z:
            q = ~z["training"]
            dose = 10 ** z["concentrations_log10"][q]
            known = z["neighbors"][q]
            target = None
            if include_centers:
                with np.load(folder / "scored_truth.npz") as measured:
                    target = measured["actual"][~measured["historical"]]
            for i, row in enumerate(roster):
                k = row["site"], row["drug"]
                record = (not row["strictly_new"], row["family"])
                if k not in selected or record < selected[k][0]:
                    reading = {
                        format(dose[i, j], ".6g"): value
                        for j, value in zip(OUTER, known[i])
                    }
                    if target is not None:
                        reading[format(dose[i, 2], ".6g")] = target[i]
                    selected[k] = (record, reading)
    wanted = {
        (s, fam, drug_id, dose): y
        for (s, drug_id), ((_, fam), curve) in selected.items()
        for dose, y in curve.items()
    }
    broad_sanger = {k: v for k, v in wanted.items() if k[0] in ("CTRPv2", "GDSC2")}
    report = check_selected_wells(root, drug, broad_sanger)
    meta = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    )
    src = drug / "dose_new_labs/source"
    for s in ("CCLE", "gCSI"):
        wanted_site = {k: v for k, v in wanted.items() if k[0] == s}
        values = defaultdict(list)
        compounds = pd.read_csv(
            src / (s + "_drugs.tsv"), sep="\t", encoding="latin-1", dtype=str
        )
        keys = compounds.groupby("drugid").inchikey.agg(set)
        keys = {k: next(iter(v)) for k, v in keys.items() if len(v) == 1}
        families = donor_map(
            meta, pd.read_csv(src / (s + "_cells.tsv"), sep="\t", dtype=str)
        )
        with (
            (src / (s + "_concentrations.tsv")).open() as a,
            (src / (s + "_viability.tsv")).open() as b,
        ):
            for conc, obs in zip(
                csv.DictReader(a, delimiter="\t"),
                csv.DictReader(b, delimiter="\t"),
                strict=True,
            ):
                if conc["id"] != obs["id"]:
                    raise ValueError("Experiment ID mismatch")
                fam = families.get(conc["cell"])
                compound = keys.get(conc["drug"])
                for name in obs.keys() - {"id"}:
                    if conc[name] in ("NA", "NaN", ""):
                        continue
                    k = s, fam, compound, format(float(conc[name]), ".6g")
                    # Even while traversing the original assay array, unopened centers are never parsed.
                    if k in wanted_site and obs[name] not in ("NA", "NaN", ""):
                        values[k].append(float(obs[name]) / 100)
        if set(values) != set(wanted_site):
            raise ValueError("Source array is missing selected measurements")
        err = max(abs(np.mean(values[k]) - v) for k, v in wanted_site.items())
        if err > 1e-8:
            raise ValueError((s, err))
        report[s] = {
            "compounds": len({k[2] for k in values}),
            "checked_doses": len(values),
            "maximum_absolute_error": err,
        }
    write_json(
        out
        / ("full_source_audit.json" if include_centers else "masked_source_audit.json"),
        report,
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("drug", type=Path)
    p.add_argument("--include-centers", action="store_true")
    a = p.parse_args()
    audit(a.project, a.drug, a.include_centers)
