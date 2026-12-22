"""Score independent same-study dose, spatial and renewal acquisitions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def evaluate(folder, frozen):
    figures = {"contact-dose-figure.png":"d1450415c21fcc5e24b058f2eace687d6d592f786fbf932dd0d9b95f7b3fcc65",
               "contact-refeed-figure.png":"7d4d0615924b79162b1bd9d463bec4a4bee3778eb4c6c40b4e07886db91c002e",
               "contact-figure1.png":"b148b6b256c20471fd1bd00080836ae6abc174908bcf2506fe420ced8f09823d"}
    for name, expected in figures.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected source figure " + name)
    checksum = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if checksum != "57abb78f87cdd257c0e2fe9171ac051cd2aa37d9e452ff72592fb31f9c579057":
        raise ValueError("Unexpected exposure forecasts")
    fit = json.loads(gzip.decompress(frozen.read_bytes()))
    # Read the top horizontal bar strokes apart from their SEM error caps.
    # Store the original figure coordinates for the axes and the observations.
    records = {"dense_24h": ([10, 1, .1, .01, .001, 0], [611.5, 92, 50],
                             [[247, 281, 396, 482, 534, 581], [147, 208, 406, 529, 583, 590]]),
               "control_IgG_48h": ([.1], [969, 704, 20], [[771], [893]]),
               "replace_48h": ([.1], [558, 409.5, 20], [[432], [463]]),
               "untreated_48h": ([.1], [558, 409.5, 20], [[468], [536]])}
    original = frozen.with_name("reentry_contact_frozen.json.gz")
    if hashlib.sha256(original.read_bytes()).hexdigest() != "f3f38fb5f28d372deaaa56c1a06dce194dbbbb106a3483a390dd9fbfd4396d9a":
        raise ValueError("Unexpected original mechanistic forecasts")
    original_forecasts = json.loads(gzip.decompress(original.read_bytes()))
    panels = {}
    for name, (doses, (bottom, upper, maximum), centers) in records.items():
        y = (bottom-np.array(centers))*maximum/(bottom-upper)
        indices = [fit["dose_grid"].index(d) for d in doses]
        panel = {}
        for algorithm, values in fit["forecast"][name].items():
            forecast = np.asarray(values)[:, indices]
            panel[algorithm] = {"mean_abs_error_pp": float(np.mean(abs(forecast-y))), "percent": forecast.tolist(),
                                "spatial_difference_mae_pp": float(np.mean(abs((forecast[0]-forecast[1])-(y[0]-y[1]))))}
        # The native cohort and smooth comparators were already sealed before
        # either the longitudinal or these spatial measurements were opened.
        for model in ("native_gamma", "fixed_quintic", "old_observer_running_max", "clock_logistic"):
            clocks = {"chronological": 48, "elapsed": 24} if name == "replace_48h" else {"protocol": 24 if name == "dense_24h" else 48}
            for clock, hour in clocks.items():
                preds = []
                for d in doses:
                    if d == 0:
                        preds.append(0.)
                    else:
                        curve = original_forecasts["predictions"][f"{model}/{d:.1f}/dose_daughters" if d >= 0.1 else f"{model}/{d}/dose_daughters"]
                        preds.append(np.interp(hour, original_forecasts["hours"], curve["pulse_1"]))
                forecast = np.array([preds, preds])
                panel["original/"+model+"/"+clock] = {"mean_abs_error_pp":float(np.mean(abs(forecast-y))),
                                                     "percent":forecast.tolist(), "spatial_difference_mae_pp":float(np.mean(abs(y[0]-y[1])))}
        panels[name] = {"dose_ng_ml": doses, "axes_and_bar_tops": [bottom, upper, maximum, centers],
                        "measured_percent": y.tolist(), "comparison": panel}
    return {"figures": figures, "forecasts_sha256": checksum, "primary": fit["primary"], "panels": panels,
            "assay": "Peripheral/interior % BrdU positive. Means approximately to 0.5 pp. Unreplenished control can overlap Figure 1 and is diagnostic only."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "frozen", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(evaluate(args.source, args.frozen), sort_keys=True, allow_nan=False).encode(), mtime=0))
