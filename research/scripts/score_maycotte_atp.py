"""Digitize the prespecified parental MCF10A ATP readout and score frozen demands."""
import math
import argparse
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from simulate_maycotte_atp import ASSAY_CLOCK, FULL_CLOCK, PLAN, finite

FORECASTS = {"standard":"0bc3bde4e54515b518d3c34a497b14953ad32269451093dcc1566c81d7456067",
             "tight":"eacdcb4675f0f2f532feec9081b6bf3eddaac3603fa8b5c7d2ede20b1eef4152"}
FIGURE = "f9d8aef9b41ca176be2310aa943911212204051000b7c4fa1a96fc084838a081"


def bar_readout(lower_y, upper_y, zero_y, tick_y, tick):
    if not all(math.isfinite(v) for v in (lower_y,upper_y,zero_y,tick_y,tick)):
        raise ValueError("Finite source coordinates required")
    if upper_y > lower_y or tick_y >= zero_y or tick <= 0:
        raise ValueError("Ascending bar with positive upward axis required")
    return (lower_y-upper_y)*tick/(zero_y-tick_y)


def center_of_line(profile, start, end, threshold=80):
    marked = np.flatnonzero(profile[start:end+1] < threshold) + start
    require(len(marked) and np.all(np.diff(marked)==1), "Expected one contiguous source line")
    return float((marked[0]+marked[-1])/2)


def source_reading(figure):
    from PIL import Image
    require(sha(figure)==FIGURE, "Unexpected source PDF embedded image")
    with Image.open(figure) as image:
        pixels = np.asarray(image.convert("RGB"))
    require(pixels.shape==(658,2148,3), "Unexpected embedded image dimensions")
    intensity = pixels.max(axis=2)
    ytick = center_of_line(intensity[:,262], 102,114)
    chart = intensity[:,299]
    zero = center_of_line(chart, 482,492)
    division = center_of_line(chart, 458,470)
    total = center_of_line(chart, 422,434)
    spread = center_of_line(intensity[:,311], 446,455, threshold=100)
    spread_mito = center_of_line(intensity[:,314], 407,417)
    # Axis is pmol/min/10,000 cells. Scale all means and errors to 1,000 cells.
    reading = {"glycolytic":bar_readout(zero,division,zero,ytick,800)/10,
               "mitochondrial":bar_readout(division,total,zero,ytick,800)/10,
               "glycolytic_SD":bar_readout(division,spread,zero,ytick,800)/10,
               "mitochondrial_SD":bar_readout(total,spread_mito,zero,ytick,800)/10}
    # Independent panel b shows the same group means as a black circle with SEM.
    point_x = center_of_line(intensity[433],1360,1390)
    point_y = center_of_line(intensity[:,1370],419,450)
    scatter = {"glycolytic":(point_x-1296)*500/(2091-1296)/10,
               "mitochondrial":(530.5-point_y)*350/(530.5-87.5)/10}
    two_pixels = 2*800/(zero-ytick)/10
    require(all(abs(reading[k]-scatter[k])<=two_pixels for k in scatter), "Two source panels disagree")
    return dict(panel_a=reading, panel_b=scatter, two_pixel_uncertainty=two_pixels,
                source_axis="pmol/min per 10,000 cells", report_axis="pmol/min per 1,000 cells",
                bar_y=[zero, division, total, ytick, spread, spread_mito], scatter_pixel=[point_x,point_y])


def run(figure):
    observed = source_reading(figure)
    grades = {}
    for grade, expected in FORECASTS.items():
        path = RESULTS/f"maycotte_atp_{grade}_bounded.json.gz"
        require(sha(path)==expected, "Quantitative measurement arrived after the signed forecast")
        grades[grade] = read_json(path)
        require(grades[grade]["protocol_sha256"]==sha(PLAN), "Changed registration")
    comparison = {}
    target = observed["panel_a"]["glycolytic"]
    for arm, condition in grades["tight"]["arms"].items():
        phases = {}
        for phase, clock in (("growth",FULL_CLOCK),("assay",ASSAY_CLOCK)):
            source = condition[phase]
            require(source["accepted_minutes"]==clock and not source["failures"], "Incomplete source trajectory")
            t = np.asarray(source["finite_states"])
            s = np.asarray(grades["standard"]["arms"][arm][phase]["finite_states"])
            accuracy = [finite.energy.scaled(np,t[:28],s[:28],1e-10),finite.energy.scaled(np,t[28:],s[28:],1e-26)]
            require(max(accuracy)<=1., "Solver grades disagree")
            stocks = source["profiles"][0]["selected_stocks_M"]
            phases[phase] = dict(scaled_accuracy=accuracy, minimum_reported_stocks_M={
                k:min(p["selected_stocks_M"][k] for p in source["profiles"]) for k in stocks})
        final = condition["assay"]["profiles"][-1]
        prediction = final["native_volume_net_ATP"]
        geometric = {str(v):prediction*v/5.25 for v in (1.422,3.753,2.90,3.07,3.24)}
        comparison[arm] = dict(demand_multiplier=condition["scale"], net=prediction,
            signed_error=prediction-target, absolute_error=abs(prediction-target),
            absolute_log2_error=abs(math.log2(prediction/target)), per_geometric_pL=geometric,
            stocks_M=final["selected_stocks_M"], ledger_M_per_min=final["ATP_ledger_M_per_min"], phases=phases)
    return dict(source_jpeg_sha256=FIGURE, forecasts_sha256=FORECASTS, registration_sha256=sha(PLAN),
                observation=observed, primary_net_glycolytic_ATP=comparison, mitochondrial_output="absent from this model")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("figure", type=Path)
    save(RESULTS/"maycotte_atp_external_score.json.gz", run(cli.parse_args().figure))
