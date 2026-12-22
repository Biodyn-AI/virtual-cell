"""Read the held Kim et al. Figure 1B peripheral and interior BrdU bars."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from contact_phenotype_multitask import bar_percent, figure

FORECAST_SHA = "0db900f529df2f6ebe8060d56dbb8cc253b0f772f1f511c0e6cc76d54dc7cf63"
BANDS = {"IgG": {"periphery": (488,524), "interior": (532,563)},
         "block": {"periphery": (631,665), "interior": (672,704)}}


def read_recipient(pixel, inset, threshold):
    axis = (969, 704, 20)
    if max(pixel[[969,903,836,770,704],451]) >= 190:
        raise ValueError("Missing Figure 1B major axis ticks")
    means = {arm: {site: bar_percent(pixel, (left+inset,right-inset), (740,968), axis, threshold=threshold)
                   for site,(left,right) in pair.items()} for arm,pair in BANDS.items()}
    return means, {arm: values["periphery"]-values["interior"] for arm,values in means.items()}


def score(path, frozen):
    if sha256(frozen.read_bytes()).hexdigest() != FORECAST_SHA:
        raise ValueError("Contact predictions changed")
    prediction = json.loads(frozen.read_text())["predicted_gap_percentage_points"]
    pixels = figure(path)
    means, observed = read_recipient(pixels, 0, 190)
    mae = {name: mean(abs(observed[arm]-prediction[arm][name]) for arm in BANDS) for name in prediction["block"]}
    intervention = observed["block"]-observed["IgG"]
    sensitivity = []
    for inset in (0,2,5):
        for threshold in (145,175,205):
            _, gaps = read_recipient(pixels, inset, threshold)
            sensitivity.append({"inset": inset, "threshold": threshold, "gaps": gaps,
                                "block_minus_IgG": gaps["block"]-gaps["IgG"]})
    return {"forecast_sha256": FORECAST_SHA, "recipient_BrdU_percent": means, "gap_pp": observed, "mean_absolute_error_pp": mae,
            "block_minus_IgG_pp": intervention, "predicted_block_minus_IgG_pp": {
                key: prediction["block"][key]-prediction["IgG"][key] for key in prediction["block"]},
            "sensitivity": sensitivity, "recipient_bands": BANDS, "recipient_axis": [969,704,20]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("forecast", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.figure, args.forecast), sort_keys=True, indent=2))
