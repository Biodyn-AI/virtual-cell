"""Audit the sealed isotope panel measurements and all their scores with an independent reader."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def fractions(values):
    raw = np.array(values, float)
    if not (0.95 <= raw.sum() <= 1.05 or 95 <= raw.sum() <= 105):
        raise ValueError("Unexpected isotopologue total")
    positive = np.clip(raw, 0, None)
    return positive / positive.sum()


def verify(root, folder):
    lung = pd.read_excel(
        root / "metabolic-lactate-flux/NSCLC_tableS1.xlsx", index_col=0
    )
    spatial = {}
    for condition, no in (("normoxia", 6), ("hypoxia", 7)):
        source = pd.read_excel(
            folder / f"source/41467_2019_9352_MOESM{no}_ESM.xlsx", header=None
        )
        compartment = source.iloc[0].ffill()
        for col in source.columns[2:]:
            time = source.iloc[1, col]
            if str(time).endswith(" min"):
                for name, rows in source.iloc[2:].groupby(0):
                    ordered = rows.set_index(1).reindex(
                        [f"m+{i}" for i in range(len(rows))]
                    )
                    spatial[condition, compartment[col], name, int(time.split()[0])] = (
                        fractions(ordered[col])
                    )
    scores = json.loads((folder / "scores.json").read_text())
    maximum = 0.0
    estimates = 0
    fractions_count = 0
    for panel, report in scores.items():
        name = panel.split("_", 1)[1]
        with np.load(folder / f"{panel}_evaluation.npz") as f:
            if name == "compartment":
                metabolites = ["citrate", "malate"]
                widths = [7, 5]
                from_book = np.array(
                    [
                        np.concatenate(
                            [spatial[(*ident.split("/"), m, 720)] for m in metabolites]
                        )
                        for ident in f["ids"]
                    ]
                )
            else:
                metabolites = (
                    ["Ser", "Gly"] if name == "amino" else ["Cit", "Fum", "Mal"]
                )
                widths = [4, 3] if name == "amino" else [7, 5, 5]
                tracer = "Q" if name == "glutamine" else "G"
                from_book = np.array(
                    [
                        np.concatenate(
                            [
                                fractions(
                                    lung.loc[
                                        ident, [f"{m}{tracer}24m{i}" for i in range(w)]
                                    ]
                                )
                                for m, w in zip(metabolites, widths)
                            ]
                        )
                        for ident in f["ids"]
                    ]
                )
            np.testing.assert_allclose(from_book, f["truth"], atol=2e-12, rtol=0.0)
            fractions_count += from_book.size
            for method, expected in report["scores"].items():
                error = np.abs(f[method] - from_book)
                per_target = np.array(
                    [
                        e.sum(1) / 2
                        for e in np.split(error, np.cumsum(widths)[:-1], axis=1)
                    ]
                )
                biological_units = defaultdict(list)
                for unit, mae in zip(f["groups"], per_target.mean(0)):
                    biological_units[unit].append(mae)
                gain = abs(
                    np.mean([np.mean(v) for v in biological_units.values()]) - expected
                )
                maximum = max(maximum, gain)
                estimates += 1
    # Figure 7 contains flat-color bars. Use median color over five adjacent
    # columns and classify channels directly, independently of the fitting code's palette.
    with Image.open(folder / "source/glutamine-000.jpg") as raw:
        image = np.array(raw.convert("RGB"), dtype=float)
    pulse = json.loads((folder / "pulse_scores.json").read_text())["0"]
    largest_pixel = 0.0
    for cell, x in (("HEK293", 481), ("HCT116", 1058)):
        rgb = np.median(image[56:379, x - 2 : x + 3], axis=1)
        rgb[:3] = rgb[3]
        rgb[-4:] = rgb[-5]
        red, green, blue = rgb.T
        color = np.select(
            [np.min(rgb, axis=1) > 185, blue - red > 35, red - blue > 35],
            [0, 1, 2],
            default=3,
        )
        seen = np.bincount(color, minlength=4) / len(color)
        largest_pixel = max(
            largest_pixel,
            float(np.max(abs(seen - np.array(pulse[cell]["observed"])))) * len(color),
        )
    if maximum > 1e-10 or largest_pixel > 2.01:
        raise ValueError("Raw-source review disagrees with reported values")
    out = dict(
        panel_scores_reproduced=estimates,
        raw_isotopologue_fractions=fractions_count,
        max_score_difference=float(maximum),
        pulse_endpoints=len(pulse),
        maximum_digitization_disagreement_pixels=largest_pixel,
    )
    (folder / "raw_verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analyses", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    verify(a.analyses, a.folder)
