"""Audit held labeling endpoints from the official workbook and the printed error bars."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from repeat_carbon_source import PANELS, axes, centers


def test_chart(folder, truth):
    alternate = {}
    discrepancies = {}
    for j, panel in enumerate(PANELS):
        im = np.asarray(Image.open(folder / f"citpanel-{j:03}.jpg").convert("RGB"))
        charts = list(zip(axes(im), panel))
        for (x, y, bot), (compound, lower, ystep, xstep) in charts:
            if compound not in truth:
                continue
            # Estimate the mean independently as the midpoint of the two error-bar
            # ends wherever the red marker and whisker form a continuous component.
            dark = im.max(2) < 188
            tx = (
                centers(dark[bot + 2 : bot + 5, x + 4 : x + 340].sum(axis=0) >= 2)
                + x
                + 4
            )
            ty = centers(dark[y : bot - 2, x - 5 : x - 1].sum(axis=1) >= 2) + y
            h = truth[compound]["hours"][0]
            slope, origin = np.polyfit(np.arange(len(tx)) * xstep, tx, 1)
            cx = int(round(slope * h + origin))
            crop = im[y - 4 : bot + 2, cx - 3 : cx + 4].astype(float)
            r, g, b = crop.transpose(2, 0, 1)
            red = (r - g > 60) & (r - b > 60)
            runs = ndimage.find_objects(ndimage.label(red.any(1))[0])
            if not runs:
                continue
            chosen = max(runs, key=lambda v: red[v[0]].sum())[0]
            middle = (chosen.start + chosen.stop - 1) / 2 + y - 4
            intercept = lower + ystep * (ty[-1] - middle) / np.median(np.diff(ty))
            value = float(np.clip(intercept, 0, 1))
            alternate[compound] = value
            discrepancies[compound] = value - truth[compound]["treated"][0]
    return alternate, discrepancies


def verify(folder):
    frame = pd.read_excel(
        folder / "source/lackner_Supplementary_Tables.xlsx",
        sheet_name="Table S8",
        header=2,
        usecols=range(5),
    )
    frame.columns = ["arm", "compound", "mass", "at", "percentage"]
    actual = (
        frame[frame.arm.eq("AZD8186") & frame.mass.eq("m+0") & frame["at"].eq("24h")]
        .set_index("compound")
        .percentage
        / 100
    )
    truth = json.loads((folder / "outcomes_0.json").read_text())
    for name, value in truth["lackner"].items():
        np.testing.assert_allclose(value["treated"][-1], actual.loc[name], atol=1e-10)
    alt, diff = test_chart(folder / "source", truth["citms"])
    estimates = json.loads((folder / "forecasts_0.json").read_text())["citms"][
        "estimates"
    ]
    names = sorted(alt.keys() & estimates.keys())
    component = set.intersection(*(set(estimates[k]) for k in names))
    mae = {
        m: float(np.mean([abs(estimates[k][m] - alt[k]) for k in names]))
        for m in component
    }
    summary = dict(
        workbook_endpoints=len(truth["lackner"]),
        chart_endpoints=len(names),
        median_chart_difference=float(np.median(np.abs(list(diff.values())))),
        max_chart_difference=max(abs(v) for v in diff.values()),
        alternate_mae=mae,
        alternate_chart_values=alt,
    )
    (folder / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        summary["workbook_endpoints"],
        len(names),
        summary["median_chart_difference"],
        summary["max_chart_difference"],
        mae["pool_and_rate"],
        min(mae.items(), key=lambda z: z[1]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    verify(a.folder)
