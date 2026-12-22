"""Forecast bulk RB S807/811 in an independent growth-factor experiment using a strict 48 h holdout."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from rb_phase import pools

SITE = "Rb_pS807_S811"
GROUPS = ("EGF", "HGF", "PBS")
CLOCKS = (1, 4, 8, 24)
T = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
COMPOSITION = "gross_rppa_treatment_composition.json"
MATRIX_SHA = "b35d62e0c687f091124a2c90517c29128ca669534190712d72b464bfefa764ab"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def specimen_clock(specimens, clocks):
    return {sample: (int(hour), replicate) for hour, group in specimens.items() if int(hour) in clocks
            for replicate, sample in group.items()}


def read_contrasts(root, matrix, clocks):
    mapping = json.loads((root / COMPOSITION).read_text())["conditions"]
    sample_map = {sid: (group, hour, rep) for group in GROUPS
                  for sid, (hour, rep) in specimen_clock(mapping[group]["specimen_ids_by_hour_and_replicate"], clocks).items()}
    if digest(matrix) != MATRIX_SHA or len(sample_map) != 3 * len(GROUPS) * len(clocks):
        raise ValueError("Unexpected RB assay or specimen roster")
    # Resolve the XLSX coordinates from the authenticated annotation. Only the
    # requested specimen cells on the two chosen antibody rows become numeric.
    records = {}
    with ZipFile(matrix) as archive:
        shared = [''.join(si.itertext()) for si in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        columns = {}
        with archive.open('xl/worksheets/sheet1.xml') as stream:
            for _, row in ET.iterparse(stream, events=('end',)):
                if row.tag != T + "row":
                    continue
                if row.get('r') == '1':
                    for cell in row:
                        label = shared[int(cell.findtext(T+'v'))]
                        if label in sample_map:
                            columns[re.match('[A-Z]+',cell.get('r')).group()] = sample_map[label]
                elif row[0].get('t') == 's':
                    # The deposited assay has one numeric first-column label. It cannot identify RB.
                    label = shared[int(row[0].findtext(T+'v'))]
                    if label in (SITE, "Rb"):
                        for cell in row[1:]:
                            col = re.match('[A-Z]+',cell.get('r')).group()
                            if col in columns:
                                records[(label, *columns[col])] = float(cell.findtext(T+'v'))
                row.clear()
    if len(records) != 2 * len(sample_map):
        raise ValueError("Missing RB measurements")
    observed = {}
    for key in ("site", "site_over_total"):
        by_arm = {}
        for group in GROUPS[:2]:
            by_arm[group] = {}
            for h in clocks:
                values = []
                for rep in "ABC":
                    site = records[SITE, group,h,rep] - records[SITE, "PBS",h,rep]
                    if key == "site_over_total":
                        site -= records["Rb", group,h,rep] - records["Rb", "PBS",h,rep]
                    values.append(site)
                by_arm[group][h] = values
        observed[key] = by_arm
    return observed


def early_scale(prediction, response):
    x, y = np.asarray(prediction), np.asarray(response)
    ss = float(np.sum(x*x))
    return max(0., float(np.sum(x*y)) / ss) if ss else 0.


def kinetics(results, prep, proxy):
    curves = {}
    for arm, filename_suffix, key in (("EGF","none","10.0"), ("HGF","HGF","40.0"), ("PBS","none","0.0")):
        filename = results / f"rb_phase_{prep}_{filename_suffix}.json.gz"
        fit = json.loads(gzip.decompress(filename.read_bytes()))
        hours = fit["hours"]
        values = pools(fit["curves"][key])[proxy]
        curves[arm] = np.array([values[hours.index(h)] for h in (*CLOCKS,48)])
    return np.stack([np.log2(curves[arm] / curves["PBS"]) for arm in GROUPS[:2]])


def saturating(y):
    clocks = np.array(CLOCKS, dtype=float)
    choices = []
    for tau in (2,8,24,72):
        x = -np.expm1(-clocks / tau)
        scale = np.dot(x,y)/np.dot(x,x)
        choices.append((sum((scale*x-y)**2), float(scale * -np.expm1(-48 / tau))))
    return min(choices)[1]


def freeze(results, matrix):
    observed = read_contrasts(results,matrix,CLOCKS)
    models = {}
    for key, early in observed.items():
        y = np.array([[np.mean(early[arm][h]) for h in CLOCKS] for arm in GROUPS[:2]])
        trend = (y[:,-1] - y[:,-2]) * (48 - 24) / (24 - 8)
        methods = {"persistence": y[:,-1], "vehicle": np.zeros(2), "half_24h": .5*y[:,-1],
                   "all_early_mean": y.mean(axis=1), "late_trend": y[:,-1]+trend,
                   "half_late_trend": y[:,-1]+.5*trend, "saturating": [saturating(a) for a in y]}
        for prep in ("gross_48", "stock_18"):
            primary = "S807_811" if key == "site" else "S807_811_fraction"
            for name, proxy in (("new",primary),("old","old_fraction")):
                native = kinetics(results,prep,proxy)
                scale = early_scale(native[:,:-1], y)
                prefix = f"{prep}_{name}"
                methods[prefix+"_raw"] = native[:,-1]
                methods[prefix+"_scaled"] = scale * native[:,-1]
                methods[prefix+"_before24_scaled"] = early_scale(native[:,:-2], y[:,:-1]) * native[:,-1]
                methods[prefix+"_anchored_change"] = y[:,-1] + scale * (native[:,-1] - native[:,-2])
        models[key] = {m: np.asarray(v).tolist() for m,v in methods.items()}
    paths = [results / f"rb_phase_{prep}_{arm}.json.gz" for prep in ("gross_48","stock_18") for arm in ("none","HGF")]
    return {"group_order": ["EGF/PBS","HGF/PBS"], "fit_hours": list(CLOCKS), "prediction_hour":48,
            "early_log2_triplicates": observed, "predictions": models, "source_sha256": digest(matrix),
            "native_sha256": {p.name:digest(p) for p in paths}, "plan_sha256": digest(results.parent / "docs/RB_EXTERNAL_TRANSFER_PLAN.md")}


def compare(results, matrix, forecast, expected):
    if digest(forecast) != expected:
        raise ValueError("Gross score must consume the frozen forecast")
    saved = json.loads(forecast.read_text())
    observations = read_contrasts(results, matrix, [48])
    report = {}
    for key, samples in observations.items():
        held = np.array([samples[a][48] for a in GROUPS[:2]])
        mean = held.mean(axis=1)
        report[key] = {"observed": mean.tolist(), "replicate_log2": held.tolist(),
                       "HGF_minus_EGF_log2": float(mean[1]-mean[0]), "scores": {}}
        for name, pred in saved["predictions"][key].items():
            values = np.array(pred)
            report[key]["scores"][name] = {"mae": float(np.mean(abs(values-mean))),
                                            "abs_error_by_arm": abs(values-mean).tolist(),
                                            "HGF_minus_EGF_abs_error": float(abs((values[1]-values[0]) - (mean[1]-mean[0])))}
    return {"forecast_sha256":expected, "outcomes":report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze","score"))
    parser.add_argument("results", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.mode == "score" and not (args.forecast and args.sha256):
        parser.error("scoring requires forecast and sha256")
    receipt = freeze(args.results,args.matrix) if args.mode == "freeze" else compare(
        args.results,args.matrix,args.forecast,args.sha256)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
