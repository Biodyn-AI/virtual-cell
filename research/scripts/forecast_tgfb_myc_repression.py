"""Fit epithelial MYC transcriptional repression using only Hartmann RNA and the source SMAD signal."""
import argparse
from pathlib import Path

import numpy as np

from forecast_tgfb_rna_delay import delayed_activity
from forecast_tgfb_smad_rna import CLOCKS, DOSES, donor_curves, exponential_response
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_myc_late_rna import MYC
from score_tgfb_smad_rna import SEALED, SEAL

FIT = RESULTS / "tgfb_myc_donor_forecast.json.gz"
PLAN = ROOT / "docs/TGFB_MYC_TRANSCRIPTION_PLAN.md"
CHASE = RESULTS / "human_rna_chase_turnover_fit.json.gz"


def repression_gain(basis, observed):
    basis, observed = np.asarray(basis), np.asarray(observed)
    require(basis.shape == observed.shape and np.isfinite(observed).all() and
            np.all((basis >= 0) & (basis <= 1)), "Invalid donor repression basis")
    gains = -np.arange(96) / 100.
    loss = [np.mean(np.abs(np.log2(1 + g*basis) - observed)) for g in gains]
    return float(gains[int(np.argmin(loss))])


def fit(directory):
    require(sha(SEALED) == SEAL and sha(CHASE) == "48f1a5587957980e2d3166ae1dde2fa77cf6c64f4edd6006dcaaa0e49aba65aa",
            "Changed signaling or RNA lifetime")
    genes = {"MYC": {"id": MYC.split(".")[0]}}
    donor = donor_curves(directory/"donor-rpkm.csv", genes)["MYC"]
    require(donor["eligible"], "MYC lost donor support")
    source = read_json(SEALED)
    chase = read_json(CHASE)["genes"]["MYC"]["calibration"]
    native = chase["empirical_half_min"] * chase["raw_rate_multiplier"]
    require(np.isclose(native, 48., atol=.001), "Changed native MYC half-life")
    variants = {}
    step = source["step_minutes"]
    clocks = source["minutes"]
    train_ix = np.rint(np.array(CLOCKS)/step).astype(int)
    score_ix = np.rint(np.array(clocks)/step).astype(int)
    for lifetime, half in [("native",native),("human_chase",chase["empirical_half_min"])]:
        variants[lifetime] = {}
        for profile, delay in [("direct",0.),("delayed",480.)]:
            basis = {}
            for dose, sample in source["ratios"].items():
                activity = np.clip((np.array(sample) - source["ratios"]["0.0"]) / source["donor_max_excess"], 0, 1)
                basis[dose] = exponential_response(delayed_activity(activity,delay,step),half,step)
            training = np.array([basis[str(d)][train_ix] for d in DOSES.values()])
            gain = repression_gain(training, donor["log2"])
            pred = np.log2(1 + gain * training)
            variants[lifetime][profile] = dict(half_minutes=half, gain=gain, donor_log2=pred.tolist(),
                donor_mae=float(np.mean(np.abs(pred-donor["log2"]))),
                recipient_log2={d:np.log2(1+gain*q[score_ix]).tolist() for d,q in basis.items()})
    return dict(donor=donor, dose_order=list(DOSES), donor_minutes=CLOCKS, recipient_minutes=clocks,
                variants=variants, donor_signal_sha256=SEAL, chase_sha256=sha(CHASE), plan_sha256=sha(PLAN))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    save(FIT,fit(args.directory))
