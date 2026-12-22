"""Predict and score 24-hour MCF10A cell spacing and density-normalized organization."""
import argparse
from collections import defaultdict
import csv
from io import TextIOWrapper
import json
from math import isfinite, log2, sqrt
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

from phenotype_multitask import ARMS, GROSS_SHA, digest, matched_effects, summarize_scores
from read_tgfb_withdrawal import worksheet

TRACKS_SHA = "96949905ca2435ce687bbae058a32509ad57a6768d9ab9eb8dad4142b4a27557"
COUNT_FORECAST_SHA = "d9300fa4a3b2ac38bd566457ae0642ee453917e2925e7dbacc83c5e2cf192fc6"
OUTCOMES = ("raw", "normalized")


def arrangement(arm, donor, mode):
    """Mitogens share the larger response of a common sign; the TGF increment is transferable."""
    if mode not in ("shared", "additive") or arm not in ARMS:
        raise ValueError("Unsupported ligand combination")
    signals = [donor[g] for g in arm.split("_") if g in ("EGF", "OSM")]
    value = sum(signals)
    if mode == "shared" and len(signals) == 2 and signals[0]*signals[1] > 0:
        value = max(signals, key=abs)
    if "TGFB" in arm:
        value += donor["TGFB"]-donor["EGF"]
    return value


def forecast(gross, count_forecast, plan):
    if digest(gross) != GROSS_SHA or digest(count_forecast) != COUNT_FORECAST_SHA:
        raise ValueError("The pinned phenotype donor or count forecast changed")
    header, *samples = worksheet(gross)
    column = {name: index for index, name in header.items()}
    readings = defaultdict(lambda: defaultdict(list))
    for row in samples:
        arm = row[column["ligand"]]
        if row[column["collection"]] == "C1" and row[column["experimentalTimePoint"]] == 24 and arm in ("PBS", "OSM", "EGF", "TGFB"):
            readings[row[column["replicate"]]][arm].append(row[column["Normalized_Second_Neighbor_Dist"]])
    # The 'count' operation in matched_effects is a positive, within-replicate log ratio.
    donors = {arm: matched_effects(readings, arm, "count") for arm in ("OSM", "EGF", "TGFB")}
    average = {arm: mean(values.values()) for arm, values in donors.items()}
    count = json.loads(count_forecast.read_text())["McLean_count"]
    forecasts = {name: {} for name in OUTCOMES}
    for arm in ARMS:
        density_term = -.5 * count[arm]["shared"]
        shared = arrangement(arm, average, "shared")
        additive = arrangement(arm, average, "additive")
        forecasts["normalized"][arm] = {"no_change": 0., "direct_EGF": average["EGF"], "shared": shared, "additive": additive}
        forecasts["raw"][arm] = {"no_change": 0., "density_only": density_term, "arrangement_only": shared,
                                 "density_and_arrangement": density_term + shared,
                                 "additive": -.5 * count[arm]["additive"] + additive,
                                 "direct_EGF": -.5 * count[arm]["direct_EGF"] + average["EGF"]}
    return {"predicted": forecasts, "C1_spatial_log2_donors": donors, "source_sha256": {
        "plan": digest(plan), "gross": digest(gross), "script": digest(Path(__file__)),
        "count_forecast": digest(count_forecast)}}


def field_spacing(positions):
    """Exact second-neighbor distances, excluding all centroids coincident with the queried point."""
    import numpy as np
    from scipy.spatial.distance import cdist

    coordinates = np.asarray(positions, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not len(coordinates) or not np.isfinite(coordinates).all():
        raise ValueError("Invalid field centroids")
    if len(coordinates) >= 3:
        distances = cdist(coordinates, coordinates)
        distances[distances == 0] = np.inf
        second = np.partition(distances, 1, axis=1)[:, 1]
        second[~np.isfinite(second)] = 1344.
        measured = float(np.median(second))
    else:
        measured = 1344.
    return measured, measured / (.5 * sqrt((1408 * 1040)/len(coordinates)))


def spacing_contrast(treated, vehicle, adjust):
    contrast = log2(treated[49] / vehicle[49])
    return contrast - log2(treated[1] / vehicle[1]) if adjust else contrast


def read_fields(tracks):
    if digest(tracks) != TRACKS_SHA:
        raise ValueError("The pinned track archive changed")
    centroids = defaultdict(dict)
    with ZipFile(tracks) as archive, archive.open("LigandCombination_LCimagingTracks.csv") as raw:
        for row in csv.DictReader(TextIOWrapper(raw)):
            if row["ImageNumber"] not in ("1", "49"):
                continue
            arm = row["treatment"]
            if arm not in (*ARMS, "PBS"):
                continue
            key = (arm, row["Metadata_Plate"], row["Metadata_Field"], int(row["ImageNumber"]))
            identifier = row["ObjectNumber"]
            if identifier in centroids[key]:
                raise ValueError("Duplicate object identifier in a field and frame")
            centroids[key][identifier] = [float(row["AreaShape_Center_X"]), float(row["AreaShape_Center_Y"])]
    fields = defaultdict(lambda: defaultdict(dict))
    for (arm, plate, field, frame), objects in sorted(centroids.items()):
        raw_distance, normalized = field_spacing(list(objects.values()))
        fields[arm, plate][frame][field] = {"cells": len(objects), "raw": raw_distance, "normalized": normalized}
    panels = defaultdict(dict)
    for (arm, plate), frames in fields.items():
        if set(frames) != {1,49} or frames[1].keys() != frames[49].keys():
            raise ValueError("Physical fields must pair across the movie")
        replicate = plate.split("_")[3]
        if replicate in panels[arm]:
            raise ValueError("Replicate labels are ambiguous")
        panels[arm][replicate] = {"plate": plate, "fields": frames}
    return panels


def score(frozen, expected_sha, tracks):
    if digest(frozen) != expected_sha:
        raise ValueError("Spatial forecast changed")
    predictions = json.loads(frozen.read_text())["predicted"]
    panels = read_fields(tracks)
    if set(panels) != {"PBS", *ARMS} or any(set(plates) != {"054","055","056"} for plates in panels.values()):
        raise ValueError("Incomplete replicate panel")
    comparisons = {}
    for endpoint in OUTCOMES:
        aggregate = {arm: {rep: {frame: median(v[endpoint] for v in fields.values())
                                 for frame, fields in plate["fields"].items()} for rep, plate in plates.items()}
                     for arm, plates in panels.items()}
        comparisons[endpoint] = {}
        for adjust in (True, False):
            actual = {arm: {rep: spacing_contrast(values, aggregate["PBS"][rep], adjust)
                            for rep, values in aggregate[arm].items()} for arm in ARMS}
            scores = {}
            for group, arms, same_plate in (("same_plate", ("OSM", "EGF_TGFB", "OSM_TGFB"), True),
                                             ("different_plate", ("EGF_OSM","EGF_OSM_TGFB"), False),
                                             ("EGF", ("EGF",), True)):
                if any((panels[arm][rep]["plate"] == panels["PBS"][rep]["plate"]) != same_plate
                       for arm in arms for rep in actual[arm]):
                    raise ValueError("Unexpected plate pairing")
                scores[group] = summarize_scores({a: actual[a] for a in arms}, {a: predictions[endpoint][a] for a in arms})
            increment = {rep: actual["EGF_OSM_TGFB"][rep]-actual["EGF_OSM"][rep] for rep in actual["EGF_OSM"]}
            delta = {m: predictions[endpoint]["EGF_OSM_TGFB"][m]-v for m,v in predictions[endpoint]["EGF_OSM"].items()}
            scores["same_plate_TGFB_increment"] = summarize_scores({"increment": increment}, {"increment": delta})
            comparisons[endpoint]["baseline_adjusted" if adjust else "endpoint_only"] = scores
    return {"forecast_sha256": expected_sha, "tracks_sha256": digest(tracks), "scores": comparisons, "field_medians": panels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="operation", required=True)
    train = modes.add_parser("forecast")
    for name in ("gross", "count_forecast", "plan"):
        train.add_argument(name, type=Path)
    evaluate = modes.add_parser("score")
    evaluate.add_argument("frozen", type=Path)
    evaluate.add_argument("sha256")
    evaluate.add_argument("tracks", type=Path)
    args = parser.parse_args()
    if args.operation == "forecast":
        report = forecast(args.gross, args.count_forecast, args.plan)
    else:
        report = score(args.frozen, args.sha256, args.tracks)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
