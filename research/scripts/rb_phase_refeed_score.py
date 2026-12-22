"""Digitize Kim Fig. 1C and compare the prespecified post-refeed forecasts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


FROZEN = "670891fb8840354260b2b1b97dcb70d96cb2328fa60a7478586cf1ebd16daedf"
SOURCE = "782aae89cbb6fc03ece42f93441d7a42f8602ef94c09bb0384073e9877366d3c"


def measurements(path):
    if sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected published figure")
    # These are the calibrated axes of Fig. 1C in full-resolution image pixels.
    # Only 8 of 11 green rings can be distinguished reliably from red/other rings.
    y0, y80 = 623.5, 215.5
    marker_y = {8:569,10:522,11:462,12:380,13:378,15:253,16:237,18:243}
    def prevalence(y):
        return float(80*(y0-y)/(y0-y80))
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    red, green, blue = rgb.transpose(2,0,1)
    mask = (green>red+35) & (green>blue+30)
    # Away from symbol outlines, the median green pixel in a column lies on the
    # author's fitted curve. Average its local left/right slopes to the clock.
    fitted = {}
    for hour in range(8,19):
        x = 1415 + 49*(hour-8)
        samples = []
        for offset in [*range(-21,-11),*range(12,22)]:
            column = x+offset
            if 1415 < column < 1905:
                ys = np.where(mask[215:624,column])[0]
                if len(ys):
                    samples.append((offset,float(np.median(215+ys))))
        offsets, levels = np.array(samples).T
        center_y = np.polynomial.polynomial.polyfit(offsets, levels, 1)[0]
        fitted[hour] = prevalence(center_y)
    return {"marker_center_y":marker_y,"axis_y_0":y0,"axis_y_80":y80,
            "markers":{h:prevalence(y) for h,y in marker_y.items()},"published_fitted_curve":fitted}


def evaluate(figure, forecasts):
    if sha256(forecasts.read_bytes()).hexdigest() != FROZEN:
        raise ValueError("Unexpected prediction file")
    obs = measurements(figure)
    frozen = json.loads(gzip.decompress(forecasts.read_bytes()))
    ledger = {"source_sha256":SOURCE,"forecast_sha256":FROZEN,"observations":obs,"primary":frozen["primary"]}
    for key in ("markers","published_fitted_curve"):
        times = list(obs[key])
        target = list(obs[key].values())
        indices = [frozen["hours"].index(t) for t in times]
        projections = {k:np.asarray(v)[indices] for k,v in frozen["predicted"].items()}
        ledger[key] = {"hours":times,"percent":target,"predicted":{k:v.tolist() for k,v in projections.items()},
                       "mae_pp":{k:float(np.mean(np.abs(v-target))) for k,v in projections.items()}}
    return ledger


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure",type=Path)
    p.add_argument("forecasts",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.figure,a.forecasts),sort_keys=True,allow_nan=False,indent=2)+"\n")
