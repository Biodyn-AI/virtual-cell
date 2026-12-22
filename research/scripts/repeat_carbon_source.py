"""Read the authors' workbook and experimental markers of the CIT-MS supplement."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from openpyxl import load_workbook

# Printed bottom y tick, spacing between successive ticks and regular x-tick step (hours).
PANELS = [
    [
        ("Adenosine", 0.4, 0.1, 5),
        ("ADP ribose", 0.4, 0.1, 5),
        ("AMP", 0.4, 0.1, 5),
        ("Cytidine", 0.6, 0.1, 2),
        ("dCDP", 0.2, 0.2, 5),
        ("dCTP", 0.2, 0.2, 5),
    ],
    [
        ("NAD", 0.5, 0.1, 5),
        ("NADH", 0.5, 0.1, 5),
        ("NADP", 0.5, 0.1, 5),
        ("UDP", 0.2, 0.2, 5),
        ("UDP-GlcNAc", 0.5, 0.1, 5),
        ("GDP", 0.5, 0.1, 5),
    ],
    [
        ("Fructose 6-phosphate", 0, 0.2, 5),
        ("Lactate", 0, 0.2, 5),
        ("Xylitol", 0, 0.2, 5),
        ("Glucose", 0, 0.2, 2),
        ("Fructose", 0, 0.2, 5),
        ("Glucose 1,6 diphosphate", 0, 0.2, 5),
    ],
    [
        ("Succinate", 0.8, 0.05, 2),
        ("Citrate", 0.6, 0.1, 2),
        ("Aconitate", 0.6, 0.1, 2),
        ("alpha-Ketoglutaric", 0.7, 0.1, 5),
    ],
    [
        ("Asparagine", 0.6, 0.1, 2),
        ("Glutathione", 0.8, 0.05, 5),
        ("Hydroxyproline", 0.8, 0.05, 5),
        ("Sarcosine", 0.5, 0.1, 2),
        ("Alanine", 0.6, 0.1, 2),
        ("Serine", 0.8, 0.05, 5),
    ],
    [
        ("Glutamine", 0.8, 0.05, 2),
        ("Glutamic acid", 0.8, 0.05, 2),
        ("Aspartate", 0.6, 0.1, 2),
        ("Adenosyl-L-homocysteine", 0.5, 0.1, 5),
        ("Acetyl-L-glutamine", 0.6, 0.1, 5),
        ("2-Methylglutaric acid", 0.8, 0.05, 2),
    ],
]
CLASSES = ["nucleotide", "nucleotide", "carbohydrate", "TCA", "amino", "amino"]


def centers(mask):
    return np.array(
        [
            0.5 * (s[0].start + s[0].stop - 1)
            for s in ndimage.find_objects(ndimage.label(mask)[0])
        ]
    )


def axes(image):
    dark = image.max(2) < 180
    vert = ndimage.binary_opening(dark, structure=np.ones((62, 1)))
    horiz = ndimage.binary_opening(dark, structure=np.ones((1, 75)))
    boxes = []
    for sy, sx in ndimage.find_objects(ndimage.label(vert)[0]):
        for ry, rx in ndimage.find_objects(ndimage.label(horiz)[0]):
            if abs(ry.start - sy.stop) < 5 and abs(rx.start - sx.start) < 8:
                boxes.append((sx.start, sy.start, ry.start))
    return sorted(boxes, key=lambda box: (round(box[1] / 60), box[0]))


def marker_y(rgb, center, top, bottom, condition, offset=0):
    """Locate a filled mean marker, excluding the thin fitted line and error bar."""
    x = int(round(center)) + offset
    patch = rgb[top : bottom + 1, x - 5 : x + 6].astype(float)
    r, g, b = patch.transpose(2, 0, 1)
    if condition == "on":
        mask = (r > g + 43) & (r > b + 43)
        template = np.ones((5, 5), dtype=float)
    else:
        mask = (b > g + 38) & (b > r + 38)
        template = np.array(
            [
                [0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ],
            float,
        )
    densities = (
        ndimage.correlate(mask.astype(float), template, mode="constant")
        / template.sum()
    )
    # Restrict the center to the scheduled sample rather than picking a nearby fitted segment.
    section = densities[:, 4:7]
    score = float(section.max())
    if score < 0.60:
        return None, score
    rows = np.flatnonzero(section.max(axis=1) >= max(0.60, score - 0.045))
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    candidates = sorted(runs, key=lambda v: (-section[v].max(), -len(v)))
    if (
        len(candidates) > 1
        and section[candidates[1]].max() >= score - 0.035
        and abs(candidates[1].mean() - candidates[0].mean()) > 6
    ):
        return None, score
    return top + float(candidates[0].mean()), score


def cit(folder, truth, offset=0):
    out = {}
    excluded = {}
    for j, panels in enumerate(PANELS):
        im = np.asarray(Image.open(folder / f"citpanel-{j:03}.jpg").convert("RGB"))
        boxes = axes(im)
        if len(boxes) != len(panels):
            raise ValueError("Unexpected number of calibrated axes")
        prepared = [(im, box, labels) for box, labels in zip(boxes, panels)]
        if j == 3:
            # One printed plot is tilted independently. Its baseline slopes downward by
            # 0.93 degrees. Rotate this panel so printed ticks use the common calibration.
            rectified = np.array(
                Image.fromarray(im)
                .crop((925, 6, 1428, 425))
                .rotate(0.93, resample=Image.Resampling.BICUBIC, fillcolor="white")
            )
            angled = axes(rectified)
            if len(angled) != 1:
                raise ValueError("Missing rectified malate axis")
            prepared.append((rectified, angled[0], ("Malate", 0.5, 0.1, 1)))
        for im, (x, y, bot), (compound, low, dy, dx) in prepared:
            dark = im.max(2) < 188
            xt = (
                centers(dark[bot + 2 : bot + 5, x + 4 : x + 340].sum(axis=0) >= 2)
                + x
                + 4
            )
            yt = centers(dark[y : bot - 2, x - 5 : x - 1].sum(axis=1) >= 2) + y
            if (
                len(xt) < 4
                or len(yt) < 4
                or np.ptp(np.diff(yt)) > 5
                or np.ptp(np.diff(xt)) > 4
            ):
                raise ValueError(f"Irregular axis ticks in {compound}")
            sx, ox = np.polyfit(np.arange(len(xt)) * dx, xt, 1)
            sy, oy = np.polyfit(yt, low + dy * np.arange(len(yt) - 1, -1, -1), 1)
            final = 27 if dx == 5 else int(dx * (len(xt) - 1))
            schedule = [h for h in (0, 0.5, 1, 2, 4, 8, 12, 27) if h <= final]
            series = {"hours": [], "reference": [], "treated": [], "class": CLASSES[j]}
            diagnostics = []
            for h in schedule:
                if truth and h != final:
                    continue
                conditions = (
                    (("on", "treated"),)
                    if truth
                    else (
                        (("off", "reference"),)
                        if h == final
                        else (("off", "reference"), ("on", "treated"))
                    )
                )
                values = {}
                for cond, key in conditions:
                    pos, qual = marker_y(im, ox + sx * h, y - 4, bot + 1, cond, offset)
                    if pos is None:
                        break
                    values[key] = float(np.clip(sy * pos + oy, 0, 1))
                    diagnostics.append([h, cond, round(qual, 3), pos])
                if len(values) != len(conditions):
                    continue
                series["hours"].append(h)
                for key, v in values.items():
                    series[key].append(v)
            series["markers"] = diagnostics
            series["axis_fraction_per_pixel"] = abs(float(sy))
            if final not in series["hours"] or (
                not truth and sum(t > 0 for t in series["hours"][:-1]) < 2
            ):
                excluded[compound] = "insufficient recoverable mean markers"
            else:
                out[compound] = series
    return out, excluded


def lackner(folder, truth):
    book = load_workbook(
        folder / "lackner_Supplementary_Tables.xlsx", read_only=True, data_only=True
    )
    blocks = {}
    for arm, compound, ion, time, value in book["Table S8"].iter_rows(
        min_row=4, max_col=5, values_only=True
    ):
        if ion != "m+0" or arm not in ("Vehicle", "AZD8186"):
            continue
        h = int(time.removesuffix("h"))
        if truth != (arm == "AZD8186" and h == 24):
            continue
        grid = blocks.setdefault(compound, {})
        if isinstance(value, (int, float)) and 0 <= value <= 100:
            grid[arm, h] = value / 100
    book.close()
    out = {}
    ex = {}
    for n, g in blocks.items():
        if truth:
            if ("AZD8186", 24) in g:
                out[n] = dict(hours=[24], treated=[g["AZD8186", 24]])
            continue
        early = [h for h in (1, 3, 6) if ("Vehicle", h) in g and ("AZD8186", h) in g]
        if len(early) < 2 or ("Vehicle", 24) not in g:
            ex[n] = "insufficient matched before-issue observations"
            continue
        # Glycolysis and TCA/nucleotide pools have shared pathway dependencies.
        groups = {
            "central": {
                "2pg",
                "3pg",
                "pep",
                "f16bp",
                "g1p",
                "g6p",
                "f6p",
                "pyruvate",
                "lactate",
                "a-ketoglutarate",
                "citrate",
                "succinate",
                "fumarate",
                "malate",
                "aconitate",
            },
            "nucleotide": {
                "adp",
                "amp",
                "atp",
                "udp",
                "utp",
                "udp-glucose",
                "udp-glcnac",
                "cmp-nana",
                "nad",
                "nana",
            },
        }
        category = next((k for k, members in groups.items() if n in members), "other")
        out[n] = dict(
            hours=early + [24],
            reference=[g["Vehicle", h] for h in early + [24]],
            treated=[g["AZD8186", h] for h in early],
            **{"class": category},
        )
    return out, ex


def write(folder, stage):
    source = folder / "source"
    truth = stage == "outcomes"
    if truth and not (folder / "forecast_seal.json").exists():
        raise ValueError("Freeze forecasts before reading target endpoints")
    for shift in (-1, 0, 1):
        c, ex = cit(source, truth, shift)
        l, lx = lackner(source, truth)
        payload = dict(citms=c, lackner=l, excluded=dict(citms=ex, lackner=lx))
        (folder / f"{stage}_{shift}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs", "outcomes"])
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    write(a.folder, a.stage)
