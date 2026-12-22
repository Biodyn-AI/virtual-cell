"""Compare frozen cell-cycle trajectories against the Gross 72-hour dose curves."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np

from native_growth_dose import activation, population

VECTOR_COLORS = {"EGF": "rgb(95.330811%, 38.139343%, 44.413757%)",
                 "HGF": "rgb(37.440491%, 54.519653%, 81.39801%)"}
FROZEN = {"EGF": {"1e-8": "86290264aedddfd2f63e60de9f0892c69b6697ea3cea05a8ea454743bd89087d",
                  "1e-9": "d3e491ea0495cb85a5a6b7e4194f901bb2fc818e499c9c44fd27c023cebf9e8e"},
          "HGF": {"1e-8": "8017a541f7560f9659c6a8b411e765a54a45894704460423a03548efe43c8fde",
                  "1e-9": "6140dffc8dced39a822cdc8b09285cb7d35750a5b776c81a2936cef256554b56"}}


def digitize(source):
    # Page coordinates from ticks for 0, 10, ... 40 ng/mL and 0, 20, ... 100%.
    xt = 62.5542 + np.array([.0004875, 34.648925, 69.301269, 103.949706, 138.250488])
    yt = 577.2314 - np.array([.00093125, 23.098588, 45.848588, 68.95015, 92.051713, 114.801713])
    series = {}
    with gzip.open(source, "rb") as stream:
        for _, element in ElementTree.iterparse(stream, events=("end",)):
            for ligand, color in VECTOR_COLORS.items():
                if element.get("stroke") != color or element.get("stroke-width") != "1.4":
                    continue
                matrix = re.fullmatch(r"matrix\(1, 0, 0, -1, ([\d.]+), ([\d.]+)\)", element.get("transform", ""))
                if not matrix or ligand in series:
                    raise ValueError("Unexpected dose curve transform or duplicate path")
                offset_x, offset_y = map(float, matrix.groups())
                points = re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", element.get("d"))
                rows = []
                for dx, dy in reversed(points):
                    x, y = offset_x + float(dx), offset_y - float(dy)
                    if x > xt[-1] + .45:  # An 80 ng/mL path vertex falls outside the published panel.
                        continue
                    dose = (x - xt[0]) * 40 / (xt[-1] - xt[0])
                    dose = round(dose * 10) / 10 if dose < 2 else round(dose * 2) / 2
                    value = (yt[0] - y) * 100 / (yt[0] - yt[-1])
                    uniform = 100 / (yt[0] - yt[-1])
                    # Extrapolate slightly above the highest labeled tick in the EGF curve.
                    tickwise = (np.interp(-y, -yt, np.arange(0, 101, 20)) if y >= yt[-1]
                                else 100 + (yt[-1] - y) * 20 / (yt[-2] - yt[-1]))
                    rows.append(dict(dose=dose, count=float(value), tick_calibration_difference=float(tickwise - value),
                                     vector_xy=[x, y], axis_units_per_point=uniform))
                if rows[0]["dose"] != 0 or any(a["dose"] >= b["dose"] for a, b in zip(rows, rows[1:])):
                    raise ValueError("Unexpected order of plotted doses")
                series[ligand] = rows
            element.clear()
    if set(series) != set(VECTOR_COLORS):
        raise ValueError("Missing vector curves")
    return series


def compare(series, root, grade, step):
    output = {}
    for ligand, rows in series.items():
        p = root / f"native_growth_dose_{ligand}_{grade}.json"
        if hashlib.sha256(p.read_bytes()).hexdigest() != FROZEN[ligand][grade]:
            raise ValueError("Dose trajectories differ from frozen version")
        native = json.loads(p.read_text())["areas"]
        zero, upper = rows[0], rows[-1]
        donors = series["EGF" if ligand == "HGF" else "HGF"]
        other_x = [r["dose"] / donors[-1]["dose"] for r in donors]
        other_values = [np.log(r["count"] / donors[0]["count"]) / np.log(donors[-1]["count"] / donors[0]["count"]) for r in donors]
        doses = sorted(float(d) for d in native if float(d) > 0)
        stop, low, high = upper["dose"], zero["count"], upper["count"]
        direction = {}
        records = []
        for row in rows[1:-1]:
            d = row["dose"]
            midpoint = (rows[1]["dose"] * stop) ** .5
            occupancy = d / (d + midpoint) / (stop / (stop + midpoint))
            methods = {"max_response": high, "linear_dose": population(low, high, d / stop),
                       "hill_one": population(low, high, occupancy),
                       "other_ligand": population(low, high, np.interp(d / stop, other_x, other_values))}
            for key in ("E2F_gate", "cyclinA_CDK2", "pERK"):
                v = [native[str(a)][key][step] for a in doses]
                basal = native["0.0"][key][step]
                upper_area = np.interp(np.log(stop), np.log(doses), v)
                direction[key] = "increases" if upper_area > basal else "decreases"
                f = activation(basal, np.interp(np.log(d), np.log(doses), v), upper_area)
                methods[key] = population(low, high, f)
            records.append({"dose": d, "observed": row["count"], "predictions": methods})
        errors = {m: float(np.mean([abs(r["observed"] - r["predictions"][m]) for r in records])) for m in records[0]["predictions"]}
        output[ligand] = {"mae": errors, "direction_from_vehicle": direction, "records": records}
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_svg_gz", type=Path)
    p.add_argument("results_dir", type=Path)
    args = p.parse_args()
    series = digitize(args.source_svg_gz)
    primary = compare(series, args.results_dir, "1e-9", "1")
    print(json.dumps({"measurements": series, "primary": primary,
                      "equal_ligand_mae": {m: float(np.mean([v["mae"][m] for v in primary.values()]))
                                           for m in primary["EGF"]["mae"]},
                      "standard": compare(series, args.results_dir, "1e-8", "1"),
                      "coarser_quadrature": compare(series, args.results_dir, "1e-9", "3")}, indent=2, allow_nan=False))
