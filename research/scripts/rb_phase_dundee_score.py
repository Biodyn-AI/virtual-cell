"""Recover published count means from Dundee PDF paths and score sealed forecasts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pdfplumber


PDF_SHA = "49645667bacd348c6fbc113abac97b647fcd9b2672dbad738fa52f7f2e6af540"
FORECAST_SHA = "86731116d3ee168de78d5f7dcfacdc48ead54b7b7e1a9bfe44d1ddd3ba29b29c"


def observations(path):
    if sha256(path.read_bytes()).hexdigest() != PDF_SHA:
        raise ValueError("Unexpected archived Dundee PDF")
    with pdfplumber.open(path) as doc:
        page = doc.pages[8]
        if "Cellcount(A)andcellvolume(B)" not in "".join(page.extract_text().split()):
            raise ValueError("Unexpected source panel")
        # Source Fig. 5A major tick marks span 10^3...10^7 from bottom to top.
        ticks = sorted((ln["top"] for ln in page.lines if np.isclose(ln["x0"],80.215,atol=.005)
                        and np.isclose(ln["x1"],82.035,atol=.005) and 119<ln["top"]<185),reverse=True)
        if len(ticks) != 5 or not np.allclose(np.diff(ticks),-16.06,atol=.01):
            raise ValueError("Unexpected logarithmic count scale")
        colors = {"vehicle":(1.,.836,0.,0.), "palbociclib":(0.,.945,.91,0.)}
        raw, errorbars = {}, {}
        for label,color in colors.items():
            curves = [c for c in page.curves if c["stroking_color"] == color and
                      np.isclose(c["x0"],82.035,atol=.01) and np.isclose(c["x1"],146.273,atol=.01)
                      and 115<c["top"]<175 and len(c["pts"])==4]
            if len(curves) != 1:
                raise ValueError(f"Missing or ambiguous primary count trace for {label}")
            coords = np.asarray(curves[0]["pts"])
            np.testing.assert_allclose(coords[:,0],[82.035,103.447,124.86,146.273],atol=.005)
            # These source coordinates are mean marker centers. Only 1–3 days scored.
            raw[label] = coords[:3,1].tolist()
            errorbars[label] = []
            for x,y in coords[:3]:
                bars = [line for line in page.lines if line["stroking_color"] == color
                        and np.isclose(line["x0"],x,atol=.005) and np.isclose(line["x1"],x,atol=.005)
                        and (np.isclose(line["top"],y,atol=.005) or np.isclose(line["bottom"],y,atol=.005))]
                if len(bars) != 2:
                    raise ValueError("Expected two SD bar segments centered on each mean")
                errorbars[label].append([min(b["top"] for b in bars),max(b["bottom"] for b in bars)])
    ln = np.log2(10)
    counts = {k:((3+(ticks[0]-np.asarray(rows))/np.mean(-np.diff(ticks)))*ln).tolist() for k,rows in raw.items()}
    spans = {k:((3+(ticks[0]-np.asarray(rows))/np.mean(-np.diff(ticks)))*ln)[:,::-1] for k,rows in errorbars.items()}
    rough = np.c_[spans["palbociclib"][:,0]-spans["vehicle"][:,1],
                  spans["palbociclib"][:,1]-spans["vehicle"][:,0]]
    return {"ticks_top_origin":ticks,"y_day1_2_3":raw,"log2_counts":counts,
            "log2_drug_control_extremes_from_individual_SDs":rough.tolist(),
            "uncertainty":"Descriptive SD-bar extremes. Paired errors and replicate counts by clock are unavailable."}


def score(pdf, forecasts):
    if sha256(forecasts.read_bytes()).hexdigest() != FORECAST_SHA:
        raise ValueError("Unexpected Dundee forecast")
    fit = json.loads(gzip.decompress(forecasts.read_bytes()))
    obs = observations(pdf)
    ctrl = np.asarray(obs["log2_counts"]["vehicle"])
    effect = np.asarray(obs["log2_counts"]["palbociclib"])-ctrl
    rows = {}
    for i,h in enumerate((48,72),1):
        known = np.array([1.,effect[0],ctrl[i]-ctrl[0]])
        rows[str(h)] = {key:float(np.dot(v,known)) for key,v in fit["coefficients"][str(h)].items()}
    mae = {k:float(np.mean([abs(rows[str(hr)][k]-effect[i]) for i,hr in enumerate((48,72),1)])) for k in rows["48"]}
    return {"source_sha256":PDF_SHA,"forecast_sha256":FORECAST_SHA,"observations":obs,
            "hours":[24,48,72],"measured_log2_treated_over_vehicle":effect.tolist(),"predictions_log2":rows,
            "mae_48_and_72":mae,"primary_methods":fit["primary_by_tier"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("pdf","forecast","output"):
        parser.add_argument(k,type=Path)
    a = parser.parse_args()
    a.output.write_text(json.dumps(score(a.pdf,a.forecast),sort_keys=True,allow_nan=False,indent=2)+"\n")
