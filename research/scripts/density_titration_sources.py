"""Recover plotted MCF10A density curves and the matched HMS control measurements."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


# Pixel coordinates in the lossless extraction of the author's embedded JPEG
# (1190 x 479). The highest curves overlap at late dates. Read the underlying
# line segments at these points and independently check daily rates in panel C.
SEEDS = [156.25, 312.5, 625., 1250., 2500., 5000.]
CENTERS = [[353., 328., 269., 177.5, 116.5], [314., 283.5, 219.5, 132.5, 83.5],
           [266.5, 230.5, 166.5, 94., 64.], [238.5, 197., 133.5, 75., 59.],
           [199.5, 155.5, 97.5, 60., 57.], [152.5, 113.5, 69.5, 58., 61.]]
# Separately inspected cell-center coordinates in the NIH author's manuscript.
PMC_CENTERS = [[237., 221., 182., 121., 82.], [211.5, 191., 150., 93., 61.],
               [181., 156., 114., 69., 48.], [162., 134., 91.5, 55., 45.],
               [136.5, 106.5, 69., 44., 42.], [106., 80.5, 51., 43., 46.]]


def read_figure(folder):
    from PIL import Image

    high = folder / "figure3-000.jpg"
    manuscript = folder / "nihms879267f3.jpg"
    source_image = np.asarray(Image.open(high), dtype=float)
    if source_image.shape[:2] != (479,1190) or Image.open(manuscript).size != (800,324):
        raise ValueError("Unexpected printed-figure dimensions")
    # Tick marks for 100 and 31,623 nuclei in both published panels.
    counts = 10 ** (2 + (371.-np.asarray(CENTERS))*2.5/(371.-45.))
    alternate = 10 ** (2 + (249.-np.asarray(PMC_CENTERS))*2.5/(249.-35.))
    # Colorbar tick locations 0 and 2. Saturation at zero/two makes those
    # boundary bins directional checks only; the image cannot resolve excess.
    bar = np.median(source_image[97:330,1112:1118], axis=1)
    rates = np.empty((6,4))
    for i, x in enumerate((866,907,945,985,1026,1064)):
        for day, y in enumerate((327,242,157,72)):
            color = np.median(source_image[y-4:y+5,x-4:x+5], axis=(0,1))
            distances = np.linalg.norm(bar-color,axis=1)
            levels = np.flatnonzero(distances<=distances.min()+.05)
            rates[i,day] = 2*(232-levels.mean())/232
    return {"seeds":SEEDS, "plot_days":list(range(5)), "source_sha256": {
            f.name:sha256(f.read_bytes()).hexdigest() for f in (high,manuscript)},
            "counts":counts.tolist(), "manuscript_counts":alternate.tolist(),
            "panel_c_clipped_doublings":rates.tolist()}


def read_hms(folder, unseal):
    import xlrd

    path = folder / "Screen20256_density_all.xls"
    book = xlrd.open_workbook(str(path), on_demand=True)
    sheet = book.sheet_by_name("Data")
    header = sheet.row_values(0)
    columns = {key:header.index(key) for key in ("Cell Line","Drug","Small Molecule","Small Mol Concentration","Seeding Density","Replicate",
                                                  "Total Cell Count Before Treatment","Total Control Cell Count")}
    values = defaultdict(list)
    # The endpoint publishes multiple per-plate summaries under one replicate
    # ID and seeding level, without an explicit plate ID. Collapse repeated
    # copies of each distinct summary before averaging those control counts.
    field = "Total Control Cell Count" if unseal else "Total Cell Count Before Treatment"
    for i in range(1,sheet.nrows):
        if sheet.cell_value(i,columns["Cell Line"]) != "MCF10A" or sheet.cell_value(i,columns["Drug"]) != "-":
            continue
        if sheet.cell_value(i,columns["Small Molecule"]) or float(sheet.cell_value(i,columns["Small Mol Concentration"])) != 0:
            continue
        replicate = int(sheet.cell_value(i,columns["Replicate"]))
        density = sheet.cell_value(i,columns["Seeding Density"])
        values[replicate,density].append(sheet.cell_value(i,columns[field]))
    if any(min(v)<=0 or (not unseal and len(set(v))!=1) for v in values.values()):
        raise ValueError("Inconsistent or nonpositive control count within one replicate and density")
    ids = sorted({key[0] for key in values})
    if sorted({key[1] for key in values})!=SEEDS:
        raise ValueError("Unexpected seeding levels")
    result = {"seeds":SEEDS, "replicates": ids, "source_sha256":sha256(path.read_bytes()).hexdigest(),
            "measurement":"endpoint" if unseal else "baseline",
            "counts":[[float(np.mean(sorted(set(values[i,seed])))) for seed in SEEDS] for i in ids]}
    if unseal:
        result["distinct_controls"] = [[len(set(values[i,seed])) for seed in SEEDS] for i in ids]
        result["row_weighted_counts"] = [[float(np.mean(values[i,seed])) for seed in SEEDS] for i in ids]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("mode",choices=["figure","baseline","endpoint"])
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report = read_figure(a.raw) if a.mode=="figure" else read_hms(a.raw,a.mode=="endpoint")
    a.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
