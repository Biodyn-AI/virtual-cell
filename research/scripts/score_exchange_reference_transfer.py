"""Freeze and score extracellular forecasts in Huijer mammary cultures and independent HEK293 cultures."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from exchange_reference_transfer import early_curves, forecasts, learn_mixture

HU_FILE = "calculated_metabolite_concentrations.csv"
HEK_FILE = "Metabolites_Concentrations.xlsx"
FILE_SHA = {HEK_FILE: "a0b08d5196d168d5adff3cb44ea1c50caa529e43a4419d2f7c6db67583bcd9a7", HU_FILE: "76b046b30bd8231553540e70c28715385d2f20760c28c0c4d27b805a7afca433"}
EARLY = ["persistence", "linear", "growth", "shared_slope_linear", "pooled_linear",
         "shared_slope_growth", "pooled_growth", "replicate_shrinkage"]
REFERENCE = ["control", "pooled_control", "last_offset", "mean_offset", "pooled_mean_offset", "control_change"]
FULL = EARLY + REFERENCE + ["exchange_scale", "pooled_exchange_scale"]
HU_TIMES = [16, 18, 20, 22, 24]
HEK_TIMES = [24, 48, 144, 168, 192]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_bytes(gzip.compress(json.dumps(obj, sort_keys=True, allow_nan=False).encode(), mtime=0))


def rows_to_array(keyed, metabolites, reps, times, condition):
    return np.array([[[keyed[condition, m, r, t] for t in times] for r in reps] for m in metabolites])


def huijer(path):
    if digest(path) != FILE_SHA[HU_FILE]:
        raise ValueError("Changed Huijer source")
    keyed = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            key = (row["cell_line"] + "_" + row["dox_conc"], row["amino_acid"], int(row["replicate"]), int(row["timepoint"]))
            if key in keyed:
                raise ValueError("Duplicate Huijer culture record")
            keyed[key] = float(row["final_concentration_uM"]) / 1000
    analytes = sorted({k[1] for k in keyed})
    conditions = sorted({k[0] for k in keyed})
    if len(analytes) != 22 or len(conditions) != 12 or len(keyed) != 3960:
        raise ValueError("Unexpected Huijer design")
    return {c: rows_to_array(keyed, analytes, (1,2,3), HU_TIMES, c) for c in conditions}, analytes


def hek(path, late_only):
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile
    if digest(path) != FILE_SHA[HEK_FILE]:
        raise ValueError("Changed HEK293 workbook")
    with ZipFile(path) as z:
        sheet = ET.fromstring(z.read("xl/workbook.xml")).find(".//{*}sheet")
        if sheet.attrib["name"] != "DataAnalysis" or sheet.attrib["sheetId"] != "1":
            raise ValueError("Expected the pinned DataAnalysis sheet first")
        strings = ["".join(n.itertext()) for n in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = {int(r.attrib["r"]): r for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")}

    def raw_cells(row):
        return {re.sub(r"\d+", "", c.attrib["r"]): c for c in row.findall("{*}c")}

    def label(cell):
        return strings[int(cell.findtext("{*}v"))] if cell.get("t") == "s" else ""

    # Source bytes for all rows are pinned. Held numeric cells remain XML strings until scoring.
    headings = raw_cells(rows[4])
    fields = raw_cells(rows[5])
    columns = {}
    previous = None
    for col, c in fields.items():
        if label(c) == "Conc(mM)":
            columns[col] = label(headings[previous])
        previous = col
    if len(columns) != 18:
        raise ValueError("Expected 18 named replicate-level mM concentration columns")
    keyed = {}
    for number in range(6, 46):
        cells = raw_cells(rows[number])
        match = re.fullmatch(r"(\d+)h-(Control|4mM|6mM|8mM)-R([12])", label(cells["B"]))
        if not match:
            raise ValueError("Unknown condition or replicate in DataAnalysis")
        time, condition, replicate = int(match[1]), match[2], int(match[3])
        is_held = condition != "Control" and time in HEK_TIMES[3:]
        if is_held != late_only:
            continue
        for col, name in columns.items():
            key = condition,name,replicate,time
            value = float(cells[col].findtext("{*}v"))
            if key in keyed or not np.isfinite(value):
                raise ValueError(f"Invalid paired concentration at {key}")
            keyed[key] = value
    roster = list(columns.values())
    treatments = ("4mM", "6mM", "8mM") if late_only else ("Control", "4mM", "6mM", "8mM")
    return {c: rows_to_array(keyed, roster, (1,2), HEK_TIMES[3:] if late_only else
                             HEK_TIMES if c == "Control" else HEK_TIMES[:3], c) for c in treatments}, roster


def fit_and_predict(predictions, observed, train, receiver):
    out = dict(receiver)
    weights = {}
    for label, methods in (("early_mix", EARLY), ("simple_mix", EARLY[:-1] + REFERENCE), ("full_mix", FULL)):
        weight = learn_mixture(predictions, observed, train, methods)
        weights[label] = {m: float(w) for m,w in zip(methods,weight) if w > 1.e-12}
        out[label] = sum(weight[i] * receiver[m] for i,m in enumerate(methods))
    best = min(FULL, key=lambda m: np.mean([np.abs(predictions[d][m] - observed[d]).mean() for d in train]))
    out["donor_selected_best"] = receiver[best]
    weights["donor_selected_best"] = best
    return out, weights


def training_predictions(panel):
    ref = panel["E_0"]
    observations, predictions, activity = {}, {}, {}
    for c, values in panel.items():
        if c != "E_0":
            predictions[c], factor, used = forecasts(values[..., :3], ref, HU_TIMES, .0486)
            observations[c] = values[..., 3:]
            activity[c] = [factor,used]
    return observations,predictions,activity


def summarize(predictions, observations, roster):
    arms, overall = {}, {}
    for c, pred in predictions.items():
        y = observations[c]
        arms[c] = {m: {"mean_individual_mM": float(np.abs(v-y).mean()),
                       "mean_condition_mM": float(np.abs(v.mean(axis=1) - y.mean(axis=1)).mean()),
                       "per_analyte_mM": dict(zip(roster, np.abs(v-y).mean(axis=(1,2)).tolist()))}
                   for m,v in pred.items()}
    for m in next(iter(arms.values())):
        overall[m] = {k: float(np.mean([v[m][k] for v in arms.values()]))
                      for k in ("mean_individual_mM","mean_condition_mM")}
    return {"overall": overall, "conditions": arms}


def original_subset(path):
    from vhcell.forecast import ELIGIBLE_REPLICATES, TEST_TIMES, TRAIN_TIMES, read_registered_table
    from forecast_metabolic_multitask import project_exchange
    keyed = {(r["metabolite"],r["replicate"],int(r["timepoint"])): float(r["mmol_L"]) for r in read_registered_table(path)}
    scores = {}
    clocks = [*TRAIN_TIMES,*TEST_TIMES]
    for m, reps in ELIGIBLE_REPLICATES.items():
        y = np.array([[keyed[m,r,t] for t in clocks] for r in reps])
        if len(reps) > 1:
            p = early_curves(y[:,:3],clocks,.0486)
        else:
            p = {}
            for method in EARLY:
                curve = (np.repeat(y[0,2],2) if method=="persistence" else
                         project_exchange(TRAIN_TIMES,y[0,:3],TEST_TIMES,0 if "linear" in method else .0486))
                p[method] = np.asarray([curve])
        scores[m] = {k: float(np.abs(v-y[:,3:]).mean()) for k,v in p.items()}
    return {"overall":{k:float(np.mean([v[k] for v in scores.values()])) for k in EARLY},"per_analyte": scores}


def freeze(directory, root, outdir):
    panel, names = huijer(directory/HU_FILE)
    target, external_names = hek(directory/HEK_FILE, False)
    observed, predicted, ratios = training_predictions(panel)
    validation, models = {}, {}
    for c in predicted:
        others = [d for d in predicted if d != c]
        validation[c], models[c] = fit_and_predict(predicted, observed, others, predicted[c])
    results = summarize(validation, observed, names)
    results.update({"fitted_without_held_arm": models, "activity": ratios,
                    "registered_subset":original_subset(root/"artifacts/environment/data/MCF10A_metabolomics_data_raw.csv")})
    save(outdir/"exchange_huijer_timecourses.json.gz", results)
    external, external_activity = {}, {}
    for c in target:
        if c == "Control":
            continue
        p, factor, used = forecasts(target[c], target["Control"], HEK_TIMES, 0.)
        values, coefficients = fit_and_predict(predicted, observed, list(predicted), p)
        external[c] = {k:v.tolist() for k,v in values.items()}
        external_activity[c] = [factor, used]
    save(outdir/"exchange_hek_frozen.json.gz", {"predictions":external,"weights":coefficients,
         "activity":external_activity,"analytes":external_names,"source_sha256":FILE_SHA,
         "plan_sha256":digest(root/"docs/EXCHANGE_REFERENCE_TRANSFER_PLAN.md")})


def score(directory, outdir):
    frozen = outdir/"exchange_hek_frozen.json.gz"
    locked = json.loads(gzip.decompress(frozen.read_bytes()))
    forecasts = {c:{k:np.array(v) for k,v in p.items()} for c,p in locked["predictions"].items()}
    obs, names = hek(directory/HEK_FILE, True)
    if names != locked["analytes"] or digest(directory/HEK_FILE) != locked["source_sha256"][HEK_FILE]:
        raise ValueError("Workbook changed after prediction")
    summary = summarize(forecasts,obs,names)
    summary.update({"frozen_sha256":digest(frozen),"observations":{c:y.tolist() for c,y in obs.items()}})
    save(outdir/"exchange_hek_external_scores.json.gz",summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","score"))
    cli.add_argument("directory",type=Path)
    cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument("--outdir",type=Path)
    args = cli.parse_args()
    outdir = args.outdir or args.root/"results"
    if args.mode == "freeze":
        freeze(args.directory,args.root,outdir)
    else:
        score(args.directory,outdir)
