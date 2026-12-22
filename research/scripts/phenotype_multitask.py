"""Forecast and test MCF10A S-phase and population responses to growth factors."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile


GROSS_SHA = "a1055652224ba1f0e3f1df1e767637ae417ffb5544024131043d0907b133ca26"
MCLEAN_SHA = "de57edd6e1126e233f6d04ae7dfe474d542168b5b60e1c64b10badd2bc4cbfaa"
ARMS = ("EGF", "OSM", "EGF_TGFB", "OSM_TGFB", "EGF_OSM", "EGF_OSM_TGFB")
CLOCKS = ("24", "48")
FIELDS = {"EdU": "Edu_Positive_Proportion", "count": "Well_Cell_Count"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def gross_measurements(workbook, collection, arms):
    """Read named columns, selecting the collection and ligands before converting observations."""
    if digest(workbook) != GROSS_SHA:
        raise ValueError("Unexpected Gross phenotype workbook for this registered comparison")
    readings = {outcome: {hour: defaultdict(lambda: defaultdict(list)) for hour in CLOCKS}
                for outcome in FIELDS}
    with ZipFile(workbook) as archive:
        strings = ["".join(s.itertext()) for s in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    header = {}
    for row in sheet.iterfind(".//{*}row"):
        cells = {}
        for cell in row:
            value = cell.findtext("{*}v")
            if value is not None:
                column = cell.attrib["r"].rstrip("0123456789")
                cells[column] = strings[int(value)] if cell.get("t") == "s" else value
        if not header:
            header = {v: k for k, v in cells.items()}
            continue
        if cells[header["collection"]] != collection:
            continue
        arm = cells[header["ligand"]]
        hour = cells[header["experimentalTimePoint"]]
        if arm not in arms or hour not in CLOCKS:
            continue
        replicate = cells[header["replicate"]]
        for outcome, field in FIELDS.items():
            reading = cells.get(header[field])
            if reading not in (None, "NA"):
                readings[outcome][hour][replicate][arm].append(float(reading))
    return readings


def matched_effects(replicates, arm, outcome):
    effects = {}
    for replicate, values in replicates.items():
        if not values.get("PBS") or not values.get(arm):
            raise ValueError(f"Missing {outcome} comparison {arm}/PBS for {replicate}")
        control, treated = median(values["PBS"]), median(values[arm])
        if not all(isfinite(x) for x in (treated, control)):
            raise ValueError("Nonfinite phenotype")
        if outcome == "EdU" and min(treated, control) >= 0 and max(treated, control) <= 1:
            effects[replicate] = treated - control
        elif outcome == "count" and min(treated, control) > 0:
            effects[replicate] = log2(treated / control)
        else:
            raise ValueError(f"Invalid {outcome} levels {treated}, {control}")
    if not effects:
        raise ValueError("No replicate comparisons")
    return effects


def projection(treatment, egf, vehicle, donor_effect):
    """Scale the observed EGF response by the model's relative excess over PBS."""
    if not all(isfinite(x) for x in (treatment, egf, vehicle, donor_effect)):
        raise ValueError("Nonfinite observation model input")
    if abs(egf - vehicle) <= 1e-12 * max(1., abs(egf), abs(vehicle)):
        raise ValueError("Unidentified EGF calibration")
    return donor_effect * (treatment - vehicle) / (egf - vehicle)


def count_combination(arm, donor, mode):
    if arm not in ARMS or mode not in ("shared", "additive"):
        raise ValueError("Unsupported phenotype arm or model")
    mitogens = [donor[ligand] for ligand in arm.split("_") if ligand in ("EGF", "OSM")]
    combined = max(mitogens) if mode == "shared" else sum(mitogens)
    if "TGFB" in arm:
        combined += donor["TGFB"] - donor["EGF"]
    return combined


def simulate(tolerance):
    import numpy as np
    from fit_hgf_signal_availability import FIT, HGF_MASS, preparation, trajectory
    from score_flat90_transfer import read_json

    cell, prepared, _, model_hash = preparation(tolerance, 18)
    fitted = read_json(FIT)
    if fitted["sbml_sha256"] != model_hash:
        raise ValueError("Availability fit and phenotype simulator differ")
    minutes = list(range(0, 2881, 15))
    index = cell.species.index("Ma")
    output = {}
    for arm, ligand, dose in (("PBS", "E", 0.), ("EGF", "E", 1.56), ("HGF", "HGF", 40/HGF_MASS),
                               ("HGF_pERK", "HGF", fitted["fraction"]*40/HGF_MASS)):
        amounts = trajectory(cell, prepared, ligand, dose, minutes, tolerance)[index]
        if not np.isfinite(amounts).all() or min(amounts) < 0.:
            raise ValueError("Invalid nuclear cyclin A/CDK2 trajectory")
        output[arm] = {}
        for hour in CLOCKS:
            stop = minutes.index(60*int(hour))
            # Uniform-grid trapezoids from stimulation through the observation.
            area = 15/60 * sum((a+b)/2 for a,b in zip(amounts[:stop], amounts[1:stop+1]))
            output[arm][hour] = {"EdU": float(amounts[stop]), "count": float(area)}
    return {"Ma": output, "step_minutes": 15, "solver_rtol": tolerance, "model_sha256": model_hash,
            "availability_fit_sha256": digest(FIT), "HGF_fraction_from_pERK": fitted["fraction"]}


def forecast(gross, native, plan):
    donor = gross_measurements(gross, "C1", {"PBS", "EGF", "OSM", "TGFB"})
    hgf = {outcome: {} for outcome in FIELDS}
    donor_all = {}
    activity = json.loads(native.read_text())["Ma"]
    for outcome in FIELDS:
        donor_all[outcome] = {}
        for hour in CLOCKS:
            if donor[outcome][hour]:
                donor_all[outcome][hour] = {arm: matched_effects(donor[outcome][hour], arm, outcome)
                                            for arm in ("EGF", "OSM", "TGFB")}
        for hour in CLOCKS:
            # The C1 24-hour EdU plate has no EdU staining. Only the field count is observed.
            anchor = "48" if (outcome, hour) == ("EdU", "24") else hour
            egf = mean(donor_all[outcome][anchor]["EGF"].values())
            egf_ma = activity["EGF"][anchor][outcome]
            vehicle_ma = activity["PBS"][anchor][outcome]
            response = {"no_change": 0., "direct_EGF": egf}
            for arm, label in (("HGF", "native_nominal"), ("HGF_pERK", "native_pERK"), ("EGF", "native_EGF")):
                # Before the holdout, the same fitted slope can be used for a different clock.
                relative = activity[arm][hour][outcome] - activity["PBS"][hour][outcome]
                response[label] = projection(relative, egf_ma - vehicle_ma, 0., egf)
            hgf[outcome][hour] = response
    count = {arm: mean(batch.values()) for arm, batch in donor_all["count"]["24"].items()}
    mclean = {arm: {"no_change": 0., "direct_EGF": count["EGF"],
                    **{mode: count_combination(arm, count, mode) for mode in ("shared", "additive")}}
              for arm in ARMS}
    return {"Gross_HGF": hgf, "McLean_count": mclean, "C1_donors": donor_all, "source_sha256": {
        "workbook": digest(gross), "trajectory": digest(native), "plan": digest(plan), "script": digest(Path(__file__))}}


def summarize_scores(measured, predicted):
    if not measured or set(measured) != set(predicted):
        raise ValueError("Mismatched scoring groups")
    scores = {group: {method: mean(abs(y - value) for y in measurements.values())
                      for method, value in predicted[group].items()} for group, measurements in measured.items()}
    methods = set(next(iter(scores.values())))
    if any(set(group) != methods for group in scores.values()):
        raise ValueError("Different methods across groups")
    return {"observed": measured, "MAE_by_group": scores,
            "equal_group_MAE": {name: mean(s[name] for s in scores.values()) for name in sorted(methods)}}


def mclean_values(path):
    if digest(path) != MCLEAN_SHA:
        raise ValueError("Unexpected McLean imaging table")
    with path.open(newline="") as stream:
        measurements = {}
        for row in csv.DictReader(stream):
            if float(row["hours"]) != 24:
                continue
            key = (row["Treatment"], row["Replicate"])
            count = float(row["Replicate_Cell_Count"])
            if key in measurements or not isfinite(count) or count <= 0:
                raise ValueError("Duplicate or invalid cell count")
            measurements[key] = (count, row["Plate"])
    return measurements


def score(frozen, expected_sha, gross, mclean):
    if digest(frozen) != expected_sha:
        raise ValueError("Prediction fingerprint mismatch")
    forecasts = json.loads(frozen.read_text())
    if forecasts["source_sha256"]["workbook"] != digest(gross):
        raise ValueError("Source file differs between forecast and scoring")
    observed = gross_measurements(gross, "C2", {"PBS", "EGF", "HGF"})
    gross_scores = {}
    for outcome, conditions in observed.items():
        predictions = forecasts["Gross_HGF"][outcome]
        gross_scores[outcome] = {}
        for arm in ("HGF", "EGF"):
            per_hour = {h: matched_effects(conditions[h], arm, outcome) for h in CLOCKS}
            names = ("no_change", "direct_EGF", "native_nominal", "native_pERK") if arm == "HGF" else ("no_change", "direct_EGF", "native_EGF")
            methods = {h: {k: predictions[h][k] for k in names} for h in CLOCKS}
            gross_scores[outcome][arm] = summarize_scores(per_hour, methods)
    values = mclean_values(mclean)
    predictions = forecasts["McLean_count"]
    actual, shared_plate = {}, {}
    for arm in ARMS:
        actual[arm] = {}
        plate = []
        for replicate in ("1", "2", "3"):
            treated, treated_plate = values[arm, replicate]
            control, control_plate = values["PBS", replicate]
            actual[arm][replicate] = log2(treated / control)
            plate.append(treated_plate == control_plate)
        if len(set(plate)) != 1:
            raise ValueError("Mixed within-arm plate matching")
        shared_plate[arm] = plate[0]
    mclean_scores = {}
    for label, arms in (("same_plate", ("OSM","EGF_TGFB","OSM_TGFB")), ("different_plate", ("EGF_OSM","EGF_OSM_TGFB")),
                         ("previous_EGF", ("EGF",))):
        if any(shared_plate[a] != (label != "different_plate") for a in arms):
            raise ValueError("Unexpected plate design")
        mclean_scores[label] = summarize_scores({a: actual[a] for a in arms}, {a: predictions[a] for a in arms})
    increment = {r: actual["EGF_OSM_TGFB"][r] - actual["EGF_OSM"][r] for r in ("1", "2", "3")}
    for replicate in increment:
        if values["EGF_OSM_TGFB",replicate][1] != values["EGF_OSM",replicate][1]:
            raise ValueError("Unmatched triple increment")
    diff = {m: predictions["EGF_OSM_TGFB"][m] - predictions["EGF_OSM"][m] for m in predictions["EGF_OSM"]}
    mclean_scores["same_plate_TGFB_increment"] = summarize_scores({"increment": increment}, {"increment": diff})
    return {"forecast_sha256": expected_sha, "mclean_sha256": digest(mclean), "Gross_C2": gross_scores,
            "McLean": mclean_scores, "units": {"EdU": "difference in fractions", "count": "log2 count ratio"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="operation", required=True)
    native = modes.add_parser("simulate")
    native.add_argument("--rtol", type=float, choices=(1e-9, 1e-10), default=1e-9)
    fit = modes.add_parser("forecast")
    for option in ("gross", "native", "plan"):
        fit.add_argument(option, type=Path)
    evaluation = modes.add_parser("score")
    evaluation.add_argument("frozen", type=Path)
    evaluation.add_argument("sha256")
    evaluation.add_argument("gross", type=Path)
    evaluation.add_argument("mclean", type=Path)
    args = parser.parse_args()
    if args.operation == "simulate":
        report = simulate(args.rtol)
    elif args.operation == "forecast":
        report = forecast(args.gross, args.native, args.plan)
    else:
        report = score(args.frozen, args.sha256, args.gross, args.mclean)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
