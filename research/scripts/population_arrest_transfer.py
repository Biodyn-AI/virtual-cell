"""Transport an RB-based arrest trajectory to measured population growth in MCF10A."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.integrate import cumulative_trapezoid

from phase_clock_transfer import write_json
from rb_phase import percent

DRUGS = {"Palbociclib": "CDK46i", "Trametinib": "MEKi"}
REAGENTS = {"10071-101-2": "Palbociclib", "10142-101-4": "Trametinib"}
COLS = ("Mean Total Cell Count After Treatment", "Mean Total Control Cell Count")


def records(path, sheet):
    with ZipFile(path) as archive:
        strings = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        table = ET.fromstring(archive.read(f"xl/worksheets/sheet{sheet}.xml"))
    header = {}
    for row in table.iterfind(".//{*}row"):
        fields = {}
        for cell in row:
            value = cell.findtext("{*}v")
            if value is not None:
                fields[cell.attrib["r"].rstrip("0123456789")] = strings[int(value)] if cell.get("t") == "s" else value
        if not header:
            header = fields
        else:
            yield {header[k]: v for k, v in fields.items() if k in header}


def trajectories(path, until):
    values = defaultdict(lambda: defaultdict(list))
    for row in records(path, 3):
        drug = row["DrugName"]
        t = float(row["Time Point (hr)"])
        if drug not in DRUGS or t > until:
            continue
        dose = float(row["Small Mol Concentration (uM)"])
        if all(c in row and float(row[c]) > 0 for c in COLS):
            effect = np.log2(float(row[COLS[0]]) / float(row[COLS[1]]))
            values[(drug, dose)][t].append(effect)
    return {key: (np.array(sorted(series)), np.array([np.median(series[t]) for t in sorted(series)]))
            for key, series in values.items()}


def bracket(times, readings, hour):
    if hour < times[0] or hour > times[-1]:
        return None
    return float(np.interp(hour, times, readings))


def exposure(clock, blocked_entry, transit):
    if transit:
        # The initial committed cohort can divide. Arrest reaches mitosis as a
        # first-order residence-time process driven by reduced entry at G1/S.
        realized = np.zeros(len(clock))
        for i, dt in enumerate(np.diff(clock), 1):
            retention = np.exp(-dt / transit)
            realized[i] = retention * realized[i-1] + (1 - retention) * (blocked_entry[i-1] + blocked_entry[i]) / 2
    else:
        realized = blocked_entry
    return cumulative_trapezoid(realized, clock, initial=0.)


def native_bases(folder):
    load = lambda name: json.loads(gzip.decompress((folder / name).read_bytes()))
    full = load("rb_phase_min_frozen.json.gz")
    grid = np.asarray(full["hours"])
    anchors = [full["forecasts"][arm]["48"]["molecular"]["S807_811"] for arm in ("withdrawal", "control")]
    marker = lambda x: percent(np.asarray(x), anchors, [2.18, 86.33], "lognormal")
    fed = marker(full["curves"]["control"]["pRBpp"])
    outputs = {}
    for drug, code in DRUGS.items():
        sim = load(f"rb_phase_drug_original_{code}.json.gz")
        clock = np.asarray(sim["hours"])
        treated = marker(sim["curves"]["primary"]["pRBpp"])
        keep = clock <= 48
        fraction = np.clip(1 - treated[keep] / np.maximum(np.interp(clock[keep], grid, fed), 1.e-6), 0., 1.)
        # The simulation releases the drug at 48 h. Only the exposed interval
        # supplies a basis; for 48–72 h continue the last on-treatment entry loss.
        blocked = np.interp(grid, clock[keep], fraction)
        outputs[drug] = {"native": exposure(grid, blocked, 0.), "native_delay": exposure(grid, blocked, 8.),
                         "delay": exposure(grid, np.ones(len(grid)), 8.)}
    return grid, outputs


def local_methods(times, contrast, grid, bases, horizon):
    use = times <= 24
    t, y = times[use], contrast[use]
    if len(t) < 4 or t[-1] < 18:
        raise ValueError("Short first-day prefix")
    recent = t >= 12.
    late_slope = np.polyfit(t[recent], y[recent], 1)[0]
    end = y[-1]
    quad = np.linalg.lstsq(np.column_stack([t, t**2]), y, rcond=None)[0]
    predictions = {"persistence": end, "rate": horizon * (t @ y) / (t @ t),
                   "recent_rate": end + (horizon-t[-1]) * late_slope,
                   "quadratic": quad @ [horizon, horizon**2], "no_effect": 0.}
    for key, basis in bases.items():
        early = np.interp(t, grid, basis)
        if early @ early < 1.e-10:
            raise ValueError("Insufficient variation in predicted entry blockade")
        predictions[key] = (early @ y) / (early @ early) * np.interp(horizon, grid, basis)
    return predictions


def external_doses(path):
    # Only design fields are used here. The outcomes are read in a separate pass
    # after the forecasts for all test panels are sealed.
    return sorted({(REAGENTS[r["Small Molecule"]], float(r["concentration"])) for r in records(path, 4)
                   if r.get("Small Molecule") in REAGENTS and float(r["concentration"]) > 0.})


def external_groups(path):
    values = defaultdict(list)
    for r in records(path, 4):
        drug = REAGENTS.get(r.get("Small Molecule"))
        if not drug or r.get("timepoint", "72") != "72":
            continue
        group = (r.get("cell_line", r.get("Cell")), r.get("barcode"))
        count, control = float(r["cell_count"]), float(r["cell_count__ctrl"])
        if min(count, control) > 0:
            values[drug, float(r["concentration"]), group].append(float(np.log2(count/control)))
    return values


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(raw, results):
    rolling = sorted(raw.glob("Screen2031[234]*"))
    multigroup = sorted(raw.glob("*2019*"))
    donor = trajectories(rolling[0], np.inf)
    grid, by_drug = native_bases(results)
    panels = {}
    for path in rolling[1:]:
        outputs = []
        for (drug, dose), (t, y) in trajectories(path, 24.).items():
            if (drug, dose) not in donor:
                continue
            dt, dy = donor[drug, dose]
            direct = bracket(dt, dy, 48.)
            pre = bracket(dt, dy, t[-1])
            if direct is None or pre is None:
                continue
            preds = local_methods(t, y, grid, by_drug[drug], 48.)
            preds.update(donor=direct, donor_change=float(y[-1] + direct - pre))
            for model in ("rate","recent_rate","delay","native_delay"):
                preds["mix_" + model] = (preds[model] + preds["donor_change"])/2.
            outputs.append({"drug": drug, "dose": dose, "pred": preds})
        panels[path.name] = outputs
    donors72 = defaultdict(dict)
    for (drug, dose), (t, y) in donor.items():
        original = bracket(t, y, 72.)
        if original is None:
            continue
        predictions = local_methods(t, y, grid, by_drug[drug], 72.)
        a, b = bracket(t, y, 24.), bracket(t, y, 48.)
        predictions.update(donor=original, day_two_rate=2*b-a, day_two_persistence=b)
        donors72[drug][dose] = predictions
    for path in multigroup:
        outputs = []
        for drug, dose in external_doses(path):
            available = sorted(donors72[drug])
            if not available[0] <= dose <= available[-1]:
                continue
            methods = {k:float(np.interp(np.log(dose), np.log(available), [donors72[drug][d][k] for d in available]))
                       for k in donors72[drug][available[0]]}
            outputs.append({"drug":drug, "dose":dose, "pred":methods})
        panels[path.name] = outputs
    return {"inputs": {p.name:digest(p) for p in rolling+multigroup}, "forecasts":panels}


def score(raw, frozen, expected):
    if digest(frozen) != expected:
        raise ValueError("Forecast digest differs")
    fit = json.loads(gzip.decompress(frozen.read_bytes()))
    summary = {}
    for fname, forecasts in fit["forecasts"].items():
        path = raw/fname
        if digest(path) != fit["inputs"][fname]:
            raise ValueError("Receiving input digest differs")
        truth = defaultdict(dict)
        if "2019" in fname:
            for (drug, dose, group), values in external_groups(path).items():
                truth[drug,dose]["/".join(group)] = float(np.median(values))
        else:
            for key, (times, values) in trajectories(path, np.inf).items():
                value = bracket(times, values, 48)
                if value is not None:
                    truth[key]["recording"] = value
        grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        ledger = []
        for row in forecasts:
            for group, observed in truth[row["drug"],row["dose"]].items():
                ledger.append({"drug":row["drug"],"dose":row["dose"],"cohort":group,"observed":observed})
                for k, val in row["pred"].items():
                    grouped[k][group][row["drug"]].append(abs(observed-val))
        means = {k:{g:{d:float(np.mean(vals)) for d,vals in drugs.items()} for g,drugs in groups.items()}
                 for k,groups in grouped.items()}
        summary[fname] = {"observations":ledger,"group_drug_mae":means,"mae":{k:float(np.mean(
            [np.mean(list(drugs.values())) for drugs in gs.values()])) for k,gs in means.items()}}
    return {"forecast_sha256":expected,"panels":summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","score"))
    parser.add_argument("raw",type=Path)
    parser.add_argument("model_or_forecast",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--expected")
    a=parser.parse_args()
    out=freeze(a.raw,a.model_or_forecast) if a.mode == "freeze" else score(a.raw,a.model_or_forecast,a.expected)
    write_json(a.output,out)
    print(digest(a.output))
