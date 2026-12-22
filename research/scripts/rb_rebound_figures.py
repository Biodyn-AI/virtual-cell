"""Recover phase-conditional fractions from Hafner Fig. 5 and band ratios from Herrera Fig. 1."""
import numpy as np
from PIL import Image

from hms48_source import digest

HAFNER = "4e56daabe3cde7b4ef14182539ee11fc0df23e533f457737d5ff46628ab6911e"
DOSES = [3.2, 1., .3, .1, 0.]
DRUGS = ["Ribociclib", "Palbociclib", "Abemaciclib"]
# Rough peak coordinates in the original 1774x1923 embedded figure (front to back).
# Each opposing DNA peak has a separate ROI. Local refinement uses the black top contour.
PEAKS = [
    [[[121,164,205,245,290],[238,224,194,231,221],[239,280,322,361,405],[445,420,391,351,320]],
     [[738,781,819,856,898],[249,244,249,229,208],[849,899,935,971,1013],[469,430,392,359,332]]],
    [[[123,163,205,246,289],[837,796,775,765,805],[240,280,321,362,404],[1029,1004,975,946,903]],
     [[741,778,820,859,897],[827,810,811,817,793],[858,893,935,973,1013],[1052,1024,986,947,915]]],
    [[[122,163,204,249,290],[1516,1454,1382,1334,1384],[239,278,321,364,404],[1573,1542,1546,1524,1483]],
     [[730,777,824,864,898],[1524,1424,1357,1361,1372],[850,895,940,980,1014],[1584,1576,1574,1540,1494]]],
]
# Both ends of each dose's oblique DNA baseline project from measured axis intersections.
BASE_END_X = np.array([299,341,382,424,466])
BASE_END_Y = np.array([500.,474.,447.,419.,391.])


def landmark(image, guess_x, guess_y, baseline, palette, width):
    yy, xx = np.mgrid[guess_y-9:guess_y+10, guess_x-7:guess_x+8]
    black = image[yy,xx].max(axis=2) < 75
    if not black.any():
        raise ValueError(f"Cannot resolve histogram contour near {guess_x}, {guess_y}")
    top = yy[black].min()
    center = int(np.median(xx[black & (yy == top)]))
    positive, negative = 0, 0
    for x in range(center-width, center+width+1):
        # Exclude the printed black contour and accept only colors close to the legend.
        bottom = int(baseline + .345*(x-guess_x))
        pixels = image[top+2:bottom-2, x].astype(float)
        dist = np.sqrt(((pixels[:,None,:] - palette[None,:,:])**2).sum(axis=2))
        ids = np.argmin(dist, axis=1)
        close = dist.min(axis=1) < 70
        negative += int(np.sum(close & (ids == 0)))
        positive += int(np.sum(close & (ids == 1)))
    if not positive + negative:
        raise ValueError(f"No unambiguous marker pixels at {center}, {top}")
    return dict(positive_fraction=positive/(positive+negative), positive_pixels=positive,
                negative_pixels=negative, x=center, top_y=int(top), baseline_y=float(baseline))


def hafner(path):
    if digest(path) != HAFNER:
        raise ValueError("Unexpected Hafner figure")
    image = np.array(Image.open(path).convert("RGB"))
    measurements = {}
    for j, drug in enumerate(DRUGS):
        for k, hour in enumerate((24,48)):
            px = 608*k
            for phase, offset in (("G1",0),("G2",2)):
                xs, ys = PEAKS[j][k][offset:offset+2]
                records = {}
                for i, dose in enumerate(DOSES):
                    index = 0 if dose == 0 else j+1
                    palette = image[1854, [[465,520,580,645][index],[1080,1140,1200,1255][index]],:].astype(float)
                    end_y = BASE_END_Y[i] + [0,584,1163][j] + 2*k
                    baseline = end_y + .345*(xs[i] - BASE_END_X[i] - px)
                    records[str(dose)] = {str(w):landmark(image,xs[i],ys[i],baseline,palette,w) for w in (1,3,5)}
                measurements[f"{drug}_{hour}_{phase}"] = records
    return measurements


def printed_band(image, x, top, bottom, half_width, optical):
    # Estimate background independently in each image column from both margins of the strip.
    lane = np.asarray(image[top:bottom, x-half_width:x+half_width+1], float)
    background = np.median(np.concatenate((lane[:5], lane[-5:]), axis=0), axis=0)
    inside = lane[7:-7]
    density = np.log((background+1)/(inside+1)) if optical else (background-inside)
    return float(np.maximum(density, 0.).mean())


def herrera(path):
    if digest(path) != "255f6d6c04e9a4b724109f3718048b629f92487e1f7f17e70ca26bef322fa773":
        raise ValueError("Unexpected Herrera microscopy/blot panel")
    image = np.asarray(Image.open(path).convert("L"))
    panels = {}
    for panel, xs, intervals in (
        ("C", [300,389,477,566], [(1853,1927),(1959,2030),(2454,2526)]),
        ("D", [1143,1241,1336,1430,1523], [(1919,1987),(2015,2085),(2280,2346)])):
        variants = {}
        for width in (18,26,32):
            for optical in (False, True):
                phospho, total, actin = np.array([[printed_band(image,x,a,b,width,optical) for x in xs]
                                                 for a,b in intervals])
                variants[f"{width}_{'OD' if optical else 'intensity'}"] = {
                    k:(v/v[0]).tolist() for k,v in (("phospho_total",phospho/total),
                          ("phospho_actin",phospho/actin),("total_actin",total/actin))}
        panels[panel] = variants
    return panels
