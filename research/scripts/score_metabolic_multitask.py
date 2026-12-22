"""Score flux transfer and late extracellular concentration in Brodsky MCF10A cultures."""
import argparse
import csv
import gzip
import hashlib
import json
from math import isfinite, log
from pathlib import Path
import re
from statistics import mean
from xml.etree import ElementTree as ET

from forecast_metabolic_multitask import METABOLITES, forecast_medium, transfer_medium

CONDITIONS = ("control", "high_lactate")


def observations(article, appendix_text):
    table = ET.parse(article).find(".//table-wrap")
    if table.findtext("label") != "Table 1":
        raise ValueError("Missing flux table")
    headers = " ".join(" ".join(table.find(".//thead").itertext()).split())
    if "MCF 10A" not in headers or "High-Lactate" not in headers:
        raise ValueError("Unexpected flux table header")
    flux = {k: {} for k in CONDITIONS}
    for row in table.findall(".//tbody/tr"):
        cells = ["".join(x.itertext()).strip() for x in row]
        target = cells[0].partition(" (")[0].lower()
        if not cells[1] and target == "amino acid":
            continue
        for cond, index in zip(CONDITIONS, (1, 3)):
            flux[cond][target] = {"mean": float(cells[index]), "sd": float(cells[index + 1])}
    if any(len(entries) != 16 for entries in flux.values()):
        raise ValueError("Missing a flux row from the parental cell line")
    summary = {k: {} for k in CONDITIONS}
    source = appendix_text.read_text()
    if "Table A." not in source or "MCF 10A" not in source or "Table B." in source:
        raise ValueError("Expected isolated MCF10A Table A on supplement page 2")
    for row in source.splitlines():
        match = re.match(r"^\s*(Glucose|Glutamine|Lactate) \(N=\d\)\s+(.*)$", row)
        if match:
            m = match[1].lower()
            vals = [float(x) for x in match[2].split()]
            if len(vals) != 8 or not all(isfinite(v) and v >= 0 for v in vals):
                raise ValueError("Invalid concentration row")
            for cond, index in zip(CONDITIONS, (0, 4)):
                summary[cond][m] = dict(zip(("early", "early_sd", "late", "late_sd"), vals[index:index+4]))
    if any(set(entries) != set(METABOLITES) for entries in summary.values()):
        raise ValueError("Missing one of the primary concentration targets")
    return flux, summary


def mae_metrics(observed, predictions):
    if set(observed) != set(predictions) or not observed:
        raise ValueError("Forecasts must cover exactly the scored targets")
    errors = {m: abs(v - predictions[m]) for m, v in observed.items()}
    return {"mae": mean(errors.values()), "absolute_errors": errors, "predictions": predictions}


def score_yield_transfer(source_dir, yields):
    """Read total medium exchange from independent assays with common within-study units."""
    richardson = ET.parse(source_dir / "PMC2440942.xml")
    table = richardson.find(".//table-wrap")
    if "MCF10-A" not in "".join(table.find("table/thead").itertext()):
        raise ValueError("Missing parental Richardson column")
    assayed = {}
    for row in table.findall(".//tbody/tr"):
        cells = ["".join(c.itertext()).strip() for c in row]
        for name, prefix in (("glucose", "Glucose uptake rate"), ("lactate", "Lactate excretion rate")):
            if cells[0].startswith(prefix):
                assayed[name] = list(map(float, cells[1].split("±")))
    michaels = ET.parse(source_dir / "michaels.bioc.xml")
    passage = next(node.text for node in michaels.findall(".//passage/text")
                   if node.text and "Glucose consumption" in node.text and "Lactate excretion" in node.text)
    other = {}
    for name, section in (("glucose", "Glucose consumption"), ("lactate", "Lactate excretion")):
        match = re.search(r"MCF-10A:\s*([\d.]+)\s*±\s*([\d.]+)", passage.split(section, 1)[1])
        if not match:
            raise ValueError("Missing parental nutrient measurement")
        other[name] = list(map(float, match.groups()))
    scores = {}
    for lab, values, unit in (("Richardson", assayed, "mmol per g protein per hour, 48 h"),
                              ("Michaels", other, "micromol per million cells in 24 h")):
        glucose, lactate = values["glucose"][0], values["lactate"][0]
        scores[lab] = {"units": unit, "mean_and_reported_uncertainty": values,
                       "observed_yield": lactate / glucose, "predictions": {
                           name: {"yield": ratio, "absolute_yield_error": abs(lactate / glucose - ratio),
                                  "lactate_native_units": glucose * ratio} for name,ratio in yields.items()}}
    return {"receivers": scores, "equal_study_yield_mae": {
        k: mean(s["predictions"][k]["absolute_yield_error"] for s in scores.values()) for k in yields}}


def run(root, source_dir):
    inputs = dict(article=source_dir/"brodsky_article.xml", appendix=source_dir/"brodsky_table_a.txt",
                  richardson=source_dir/"PMC2440942.xml", michaels=source_dir/"michaels.bioc.xml",
                  growth_figure=source_dir/"brodsky_growth.tif",
                  donor=root/"artifacts/metabolism/mcf10a_exchanges.csv",
                  coupled=root/"results/maycotte_atp_tight_bounded.json.gz")
    digests = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n,p in inputs.items()}
    if digests["growth_figure"] != "f60f7815819ec74bddc3cc4ec2f503e58a12f7296691a52f8fc73784550a970b":
        raise ValueError("Early cell-count coordinates refer to the publisher's original TIFF")
    flux, concentration = observations(inputs["article"], inputs["appendix"])
    measured = {k: {m: record["mean"] for m, record in rows.items()} for k, rows in flux.items()}
    with inputs["donor"].open() as source:
        donor = {row["metabolite"].replace("L-lactate", "lactate"): row for row in csv.DictReader(source)}
    with gzip.open(inputs["coupled"], "rt") as saved:
        growth = json.load(saved)["arms"]["native"]["growth"]
    if growth["accepted_minutes"][-1] != 1440:
        raise ValueError("Expected the frozen complete 24-hour native control")
    rates = growth["profiles"][-1]["reaction_M_per_min"]
    native_yield = rates["MCT"] / rates["GLUT"]
    # M/min * volume in L * 10^6 cells * 10^9 nmol/mol * 60 min/h.
    conversion = 5.25e-12 * 1e6 * 1e9 * 60
    absolute_native = {"glucose": -rates["GLUT"] * conversion, "lactate": rates["MCT"] * conversion}
    cross, time_courses, growth_sensitivity = {}, {}, {}
    for condition in CONDITIONS:
        target_fluxes = measured[condition]
        glucose_uptake = -target_fluxes["glucose"]
        if glucose_uptake <= 0:
            raise ValueError("Expected glucose uptake from culture medium")
        shared = sorted((donor.keys() & target_fluxes.keys()) - {"glucose"})
        obs = {m: target_fluxes[m] for m in shared}
        models = {"zero": dict.fromkeys(shared, 0.)}
        for method in ("REGP", "CORE"):
            donor_uptake = -float(donor["glucose"][method])
            models[method] = {m: glucose_uptake * float(donor[m][method]) / donor_uptake for m in shared}
        scores = {k: mae_metrics(obs, p) for k, p in models.items()}
        for entries in scores.values():
            entries["mae_over_glucose_uptake"] = entries["mae"] / glucose_uptake
            entries["amino_acid_mae"] = mean(v for m, v in entries["absolute_errors"].items() if m != "lactate")
        anchored = native_yield * glucose_uptake
        cross[condition] = dict(shared_metabolites=shared, models=scores, native_lactate_anchored=anchored,
                                native_lactate_anchored_error=abs(anchored - obs["lactate"]),
                                native_absolute=mae_metrics({m: target_fluxes[m] for m in absolute_native}, absolute_native))
        initial = {"glucose": 5., "glutamine": 3., "lactate": 0. if condition=="control" else 10.}
        early = {m: row["early"] for m, row in concentration[condition].items()}
        late = {m: row["late"] for m, row in concentration[condition].items()}
        forecasts = forecast_medium(initial, early, .017, 24, 48)
        time_courses[condition] = {k: mae_metrics(late, p) for k, p in forecasts.items()}
        # Figure 2A, original 1121 × 2350 TIFF. Y increases down a log axis.
        # Read only the common 0 h marker and the filled/open 24 h diamonds.
        y24 = 259. if condition == "control" else 274.
        per_pixel = log(8.) / (663. - 18.5)
        early_rate = (397. - y24) * per_pixel / 24.
        growth_sensitivity[condition] = {}
        for label, rate in (("early_counts", early_rate), ("Huijer", .0486)):
            rates_forecast = forecast_medium(initial, early, rate, 24, 48)["integrated_biomass"]
            growth_sensitivity[condition][label] = dict(growth_per_hour=rate, **mae_metrics(late, rates_forecast))
    table_mean = {name: mean(time_courses[c][name]["mae"] for c in CONDITIONS) for name in time_courses["control"]}
    treatment = measured["high_lactate"]
    obs = {m: v for m, v in treatment.items() if m != "glucose"}
    transferred = transfer_medium(measured["control"], treatment["glucose"], native_yield)
    medium = {k: mae_metrics(obs, p) for k, p in transferred.items()}
    for entries in medium.values():
        entries["amino_acid_mae"] = mean(e for m, e in entries["absolute_errors"].items() if m != "lactate")
    donor_ratio = float(donor["lactate"]["REGP"]) / -float(donor["glucose"]["REGP"])
    basal_ratio = measured["control"]["lactate"] / -measured["control"]["glucose"]
    yields = {"native": native_yield, "Brodsky_control": basal_ratio, "Huijer_REGP": donor_ratio,
              "equal_two_donors": mean([donor_ratio, basal_ratio]), "zero": 0.}
    return dict(units={"concentration":"mM", "exchange":"nmol per million cells per hour, release positive"},
                input_sha256=digests,
                native_MCT_per_GLUT=native_yield, observed_flux=flux, observed_concentration=concentration,
                cross_study=cross, within_study_medium_transfer=medium, concentration_forecasts=time_courses,
                concentration_mae_across_six_endpoints=table_mean, growth_sensitivity=growth_sensitivity,
                further_yield_transfer=score_yield_transfer(source_dir, yields))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-dir", required=True, type=Path)
    opts = parser.parse_args()
    print(json.dumps(run(opts.root, opts.source_dir), indent=2, sort_keys=True, allow_nan=False))
