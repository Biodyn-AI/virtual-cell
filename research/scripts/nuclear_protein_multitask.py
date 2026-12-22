"""Evaluate nuclear-protein dose-response transfer with each imaging day held out in turn."""
import argparse
import gzip
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.protein_response_surface import smooth_log_dose


def donor_predictions(donor_means, dose_grid, dose):
    smoothed = smooth_log_dose(donor_means, dose_grid, dose)
    return {"no_change": 0.0, "matched_donors": donor_means[dose],
            "duration_mean": mean(donor_means.values()), "smoothed_donors": smoothed}


def evaluate(project):
    paths = [project/"results"/name for name in ("ram_nuclear_four_proteins_adaptive_myc.json.gz",
                                                "ram_nuclear_panel_parent_tight.json.gz")]
    assay, archived = [json.loads(gzip.decompress(path.read_bytes())) for path in paths]
    native = {(r["ng_ml"], r["pd_hours"]): r["nM"] for r in archived["predictions"]
              if r["clock"] == r["egf_hours"] == 16 and r["residual"] == (.1 if r["pd_hours"] else 1.)}
    all_rows, by_protein = [], {}
    for gene, study in assay["observations"].items():
        effects = {(r["dose"], r["PD_h"]): r["days"] for r in study["by_condition"]
                   if r["EGF_h"] == 16 and r["PD_h"] in (1, 2, 4) and r["dose"] > 0}
        dose_grid = sorted({dose for dose, _ in effects})
        if dose_grid != [.01, .03164, .1, .3164, 1, 3.164, 10, 31.64]:
            raise ValueError("Unexpected EGF dose grid")
        scores = {}
        for held in ("1", "2", "3"):
            remaining = {"1", "2", "3"} - {held}
            rows = []
            for hours in (1, 2, 4):
                donor = {dose: mean(values[day] for day in sorted(remaining))
                         for (dose, time), values in effects.items() if time == hours and remaining <= values.keys()}
                for dose in donor:
                    samples = effects[dose, hours]
                    if held not in samples:
                        continue
                    predictions = donor_predictions(donor, dose_grid, dose)
                    if gene in native[dose, hours]:
                        predictions["native"] = log2(native[dose, hours][gene]/native[dose, 0][gene])
                    rows.append({"protein": gene, "held_day": held, "dose": dose, "hours": hours,
                                 "observed": samples[held], "predicted": predictions})
            if not rows:
                raise ValueError("No matched held conditions")
            errors = {name: mean(abs(row["predicted"][name]-row["observed"]) for row in rows)
                      for name in rows[0]["predicted"]}
            scores[held] = {"n": len(rows), "MAE": errors}
            all_rows.extend(rows)
        equal_days = {name: mean(day["MAE"][name] for day in scores.values())
                      for name in scores["1"]["MAE"]}
        by_protein[gene] = {"days": scores, "mean_MAE": equal_days}
    panels = {}
    for label in ("all_six", "native_four"):
        panel = [v["mean_MAE"] for v in by_protein.values() if label == "all_six" or "native" in v["mean_MAE"]]
        if len(panel) != (6 if label == "all_six" else 4):
            raise ValueError("Unexpected nuclear protein coverage")
        methods = set.intersection(*(set(v) for v in panel))
        panels[label] = {k: mean(protein[k] for protein in panel) for k in methods}
    return {"panels": panels, "by_protein": by_protein, "held_rows": all_rows,
            "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}}


def held_plex(paired, dose_grid):
    """Use the opposite physical multiplex as the sole source of measured forecasts."""
    by_plex = {"R1": {}, "R2": {}}
    for label, signal in paired.items():
        dose_label, replicate = label.split("/")
        dose = float(dose_label)
        if dose != 1 and signal is not None:
            by_plex[replicate][dose] = signal
    folds = {}
    for source, receiver in (("R1", "R2"), ("R2", "R1")):
        rows = []
        for dose in sorted(by_plex[source].keys() & by_plex[receiver].keys()):
            forecast = donor_predictions(by_plex[source], dose_grid, dose)
            rows.append({"dose": dose, "observed": by_plex[receiver][dose],
                         "predicted": {name: forecast[name] for name in ("no_change", "matched_donors", "smoothed_donors")}})
        if rows:
            folds[f"{source}_to_{receiver}"] = {"rows": rows, "MAE": {
                method: mean(abs(row["predicted"][method]-row["observed"]) for row in rows)
                for method in rows[0]["predicted"]}}
    return folds


def cross_plex(assay_path):
    dose_grid = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    assay = json.loads(assay_path.read_text())
    return {"assay_sha256": sha256(assay_path.read_bytes()).hexdigest(), "sites": {
        site: held_plex(row["paired"], dose_grid) for site, row in assay["assay"].items() if row["AScore"] >= 19}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--plex-score", type=Path, help="Use the scored Feng dose workbook for a second-laboratory check")
    args = parser.parse_args()
    output = cross_plex(args.plex_score) if args.plex_score else evaluate(args.project)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
