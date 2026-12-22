"""Score a direct-glycolysis isotope readout using the blue measured M0 bars in Brodsky's supplement."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

# The PDF painter's image order differs from reading order. Identities were read
# from the title printed above each embedded chart on pages 37, 38, 43 and 44.
PANELS = {
    "glucose": {"control": {"DHAP":0, "3PG":1, "pyruvate":2, "lactate":3, "alanine":4},
                "high_lactate": {"DHAP":5, "lactate":6, "pyruvate":7, "3PG":8, "alanine":9}},
    "glutamine": {"control": {"pyruvate":5}, "high_lactate": {"pyruvate":13}}
}


def direct_glycolysis(labeled_glucose_fraction):
    """Fraction of labeled three-carbon skeletons from [1,2-13C]glucose at isotopic steady state."""
    if not 0 <= labeled_glucose_fraction <= 1:
        raise ValueError("Tracer enrichment is a fraction")
    # One doubly labeled and one unlabeled triose are formed per labeled hexose.
    return labeled_glucose_fraction / 2


def malate_retention(m0, m1):
    """Bound three-carbon product labeling after losing one carbon from four."""
    if min(m0, m1) < 0 or not 0 <= m0 + m1 <= 1:
        raise ValueError("M0 and M1 must be valid components of a measured distribution")
    # Every M2+ molecule retains a label. For M1, which carbon is lost matters.
    return 1 - m0 - m1, 1 - m0 - m1 / 4, 1 - m0


def measured_labeled_fraction(rgb, x_fraction, color_threshold):
    """Return 1−M0 from the first measured blue bar on a corrected fractional axis."""
    _, width, _ = rgb.shape
    dark = np.max(rgb[:, int(.2*width):int(.95*width)], axis=2) < 120
    axis_rows = np.where(dark.sum(axis=1) > .6 * width)[0]
    segments = np.split(axis_rows, np.where(np.diff(axis_rows) > 1)[0] + 1)
    if len(segments) != 2:
        raise ValueError("Expected the two long black outer axes of one plot")
    top, bottom = [float(np.mean(s)) for s in segments]
    column = rgb[:,int(x_fraction*width)].astype(int)
    blue = (column[:,2] >= color_threshold) & (column[:,2]-np.maximum(column[:,0], column[:,1]) > 80)
    bar = np.flatnonzero(blue & (np.arange(len(blue)) > top) & (np.arange(len(blue)) < bottom))
    if not len(bar) or bar[-1] < bottom-4 or not np.all(np.diff(bar) == 1):
        raise ValueError("Expected a continuous measured blue M0 bar rising from zero")
    return (bar[0]-top)/(bottom-top)


def ppm(path):
    with path.open("rb") as src:
        if src.readline().strip() != b"P6":
            raise ValueError("Expected a Poppler RGB PPM")
        dims = src.readline()
        while dims.startswith(b"#"):
            dims = src.readline()
        width,height = map(int,dims.split())
        if src.readline().strip()!=b"255":
            raise ValueError("Expected 8-bit channels")
        return np.frombuffer(src.read(), dtype=np.uint8).reshape(height,width,3)


def score(image_dir):
    before = {}
    batches = {}
    for tracer, conditions in PANELS.items():
        batches[tracer] = {}
        for condition, metabolites in conditions.items():
            values = {}
            for m, panel in metabolites.items():
                path = image_dir / f"{tracer}-{panel:03d}.ppm"
                before[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
                rgb = ppm(path)
                levels = [measured_labeled_fraction(rgb, x, b) for x in (.204,.213,.222) for b in (100,160,195)]
                values[m] = dict(measured=median(levels), sensitivity=[min(levels),max(levels)])
            forecast = direct_glycolysis(.95 if tracer=="glucose" else 0.)
            predictors = {"direct": forecast, "no_label": 0., "half_labeled": .5}
            scored = {}
            for k, prediction in predictors.items():
                distances = {m: abs(v["measured"]-prediction) for m,v in values.items()}
                scored[k] = dict(predicted=prediction, errors=distances, mae=mean(distances.values()),
                                 native_pool_mae=mean(v for m,v in distances.items() if m!="alanine"))
            if "3PG" in values:
                outputs = ("pyruvate", "lactate", "alanine")
                parent = values["3PG"]["measured"]
                errors = {m: abs(values[m]["measured"]-parent) for m in outputs}
                scored["measured_3PG_transfer"] = dict(predicted=parent, errors=errors, mae=mean(errors.values()),
                                                       native_pool_mae=mean(errors[m] for m in ("pyruvate","lactate")))
                scored["direct"]["same_downstream_mae"] = mean(scored["direct"]["errors"][m] for m in outputs)
            batches[tracer][condition] = dict(measurements=values, scores=scored)
    # The two MCF10A charts embedded in the overview have distinct titles.
    # Compare the full plot rectangles independently of labels and legend.
    figure_b = {}
    for condition, i in (("control", 4), ("high_lactate", 6)):
        pixels = ppm(image_dir / f"overview-{i:03d}.ppm")
        if pixels.shape != (871,883,3):
            raise ValueError("Unexpected shape for the original Figure B image")
        region = pixels[190:805]
        labeled = {}
        for m, x in zip(("DHAP","3PG","pyruvate","alanine","lactate"), (196,347,497,647,797)):
            column = pixels[:,x,:]
            red = (column[:,0] > 170) & (column[:,1] < 45) & (column[:,2] < 45)
            rows = np.flatnonzero(red & (np.arange(len(red)) > 185))
            groups = np.split(rows, np.where(np.diff(rows) > 1)[0]+1)
            # Red is the M0 component of a stacked abundance bar from y=193 to 805.
            labeled[m] = 1 - len(max(groups,key=len)) / 612
        figure_b[condition] = dict(plot_sha256=hashlib.sha256(region.tobytes()).hexdigest(), labeled=labeled)
    retention = {}
    for condition, i in (("control", 6), ("high_lactate", 12)):
        path = image_dir / f"glutamine-{i:03d}.ppm"
        before[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rgb = ppm(path)
        fractions = [1 - median(measured_labeled_fraction(rgb,x,160) for x in centers)
                     for centers in ((.200,.207,.214),(.363,.373,.383))]
        lower, central, upper = malate_retention(*fractions)
        retention[condition] = dict(M0=fractions[0], M1=fractions[1], lower=lower, central=central, upper=upper)
    transfers = {}
    for donor, receiver in (("control","high_lactate"),("high_lactate","control")):
        donor_label = batches["glutamine"][donor]["measurements"]["pyruvate"]["measured"]
        observation = batches["glutamine"][receiver]["measurements"]["pyruvate"]["measured"]
        training, target = retention[donor], retention[receiver]
        share = donor_label / training["central"]
        share_bounds = [donor_label / training["upper"], min(1., donor_label / training["lower"])]
        prediction = share * target["central"]
        transfers[receiver] = dict(donor=donor, donor_fraction=share, donor_fraction_range=share_bounds,
                                   prediction=prediction, observed=observation,
                                   prediction_range=[share_bounds[0]*target["lower"], share_bounds[1]*target["upper"]],
                                   absolute_error=abs(prediction-observation),
                                   unchanged_donor_error=abs(donor_label-observation))
    return dict(figure="Corrected experimental M0, supplement G/H and M/N", tracer_enrichment=.95,
                table=batches, ppm_sha256=before, alternative_figure_B=figure_b,
                glutamine_malate_retention=retention, glutamine_pyruvate_transfer=transfers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image_dir", type=Path)
    print(json.dumps(score(p.parse_args().image_dir), indent=2, sort_keys=True, allow_nan=False))
