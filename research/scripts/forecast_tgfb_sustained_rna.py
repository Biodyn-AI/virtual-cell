"""Forecast sustained production from sign-consistent responses in five parental-cell cultures."""
import argparse
from pathlib import Path

import numpy as np

from forecast_tgfb_myc_repression import FIT
from forecast_tgfb_rna_delay import delayed_activity
from forecast_tgfb_smad_rna import exponential_response, smad_signals
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL

FREEZE = RESULTS / "tgfb_sustained_rna_forecasts.json.gz"
DONORS = RESULTS / "tgfb_occupancy_independent_transfer.json.gz"
PLAN = ROOT / "docs/TGFB_SUSTAINED_RNA_TRANSFER_PLAN.md"
CLOCKS = np.array([2880., 4320.])


def step_fraction(times, half_minutes):
    require(half_minutes > 0 and np.all(times > 0), "Invalid RNA kinetics")
    return -np.expm1(-np.log(2) * times / half_minutes)


def conservative_gain(log_ratios, times, half_minutes):
    require(log_ratios.shape == times.shape == (5,) and np.isfinite(log_ratios).all(),
            "Expected five finite donor culture pairs")
    gains = np.expm1(np.log(2) * log_ratios) / step_fraction(times, half_minutes)
    if np.all(gains > 0) or np.all(gains < 0):
        return np.clip(gains[np.argmin(np.abs(gains))], -.95, 3.)
    return 0.


def forecast(omex):
    require(sha(DONORS) == "9698c1e8fff86606ca6a0eba693d8a826a8a450be3045bb85f32a25a05d7b22f" and
            sha(SEALED) == SEAL and sha(FIT) == "ad89bd97f7aa991d6fa0764fcddf92428a8da2021c7e9251a4a3c45109e125d9",
            "Changed donor or receptor coefficients")
    donors = read_json(DONORS)["cohorts"]
    first = donors["GSE122093"]["scores"]["FPKM"]["records"]
    second = donors["GSE89152"]["scores"]["median_ratio"]["records"]
    original = read_json(SEALED)
    myc = read_json(FIT)["variants"]["native"]
    genes = {**original["genes"], "MYC": {"id": "ENSG00000136997", "half_minutes": myc["direct"]["half_minutes"],
                                        "gain": myc["direct"]["gain"]}}
    times = np.array([720.] * 3 + [1440.] * 2)
    step = original["step_minutes"]
    signal = smad_signals(omex, step, [0., 160., 200., 400.], end_minutes=int(CLOCKS[-1]))
    predictions, gains = {}, {}
    for gene, reference in genes.items():
        if gene in first and gene in second:
            values = np.asarray(first[gene]["paired_log2"] + second[gene]["paired_log2"])
            gains[gene] = conservative_gain(values, times, reference["half_minutes"])
        else:
            gains[gene] = 0.
    for dose in (160., 200., 400.):
        direct = np.clip((signal[dose] - signal[0.]) / original["donor_max_excess"], 0, 1)
        delayed = delayed_activity(direct, 480., step)
        predictions[str(dose)] = {}
        for gene, ref in genes.items():
            half = ref["half_minutes"]
            delayed_gain = myc["delayed"]["gain"] if gene == "MYC" else ref["gain"]
            ix = (CLOCKS / step).astype(int)
            predictions[str(dose)][gene] = dict(constant=[0., 0.],
                sustained=np.log2(1 + gains[gene] * step_fraction(CLOCKS, half)).tolist(),
                linear_direct=np.log2(1 + ref["gain"] * exponential_response(direct, half, step)[ix]).tolist(),
                linear_delayed=np.log2(1 + delayed_gain * exponential_response(delayed, half, step)[ix]).tolist())
    return dict(clocks=CLOCKS.tolist(), predictions=predictions, gains=gains,
                ids={g: v["id"] for g, v in genes.items()}, historical=original["historical"],
                donor_sha256=sha(DONORS), omex_sha256=sha(omex), plan_sha256=sha(PLAN),
                runner_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("omex", type=Path)
    save(FREEZE, forecast(parser.parse_args().omex))
    print(sha(FREEZE))
