"""Fit a common RNA-response delay to Freiburg and freeze the external predictions."""
from pathlib import Path

import numpy as np

from forecast_tgfb_smad_rna import exponential_response
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL

TRAIN = RESULTS / "tgfb_smad_freiburg_rna.json.gz"
PLAN = ROOT / "docs/TGFB_RNA_DELAY_TRANSFER_PLAN.md"


def delayed_activity(activity, delay, step):
    return exponential_response(activity, delay, step) if delay else np.asarray(activity)


def pick_variant(trials):
    return min(trials, key=lambda t: (t[2], t[0], -t[1]))


def forecast():
    require(sha(SEALED) == SEAL, "Changed signed donor")
    donor = read_json(SEALED)
    freiburg = read_json(TRAIN)["scores"]["median_ratio"]["summary"]
    times = sorted(map(int, freiburg["panels"]["all"]["clocks"]))
    ix = [donor["minutes"].index(t) for t in times]
    genes = sorted(freiburg["genes"])
    observed = np.array([[np.mean(freiburg["genes"][g]["observed"][str(t)]) for t in times] for g in genes])
    gains = {g: row["gain"] for g, row in donor["genes"].items()}
    step = donor["step_minutes"]
    output = np.rint(np.array(donor["minutes"]) / step).astype(int)
    activities = {d: np.clip((np.array(r) - donor["ratios"]["0.0"]) / donor["donor_max_excess"], 0, 1)
                  for d, r in donor["ratios"].items()}
    bases, trials = {}, []
    for delay in [0, 30, 60, 120, 240, 480]:
        adjusted = {d: delayed_activity(activity, delay, step) for d, activity in activities.items()}
        bases[delay] = {g: {d: exponential_response(a, row["half_minutes"], step)[output] for d, a in adjusted.items()}
                        for g, row in donor["genes"].items()}
        design = np.array([gains[g] * bases[delay][g]["200.0"][ix] for g in genes])
        for strength in (0., .25, .5, .75, 1.):
            error = float(np.mean(np.abs(np.log2(1 + strength * design) - observed)))
            trials.append((delay, strength, error))
    original_error = next(t[2] for t in trials if t[:2] == (0, 1.))
    require(abs(original_error - freiburg["panels"]["all"]["errors"]["model"]) < 1e-9, "Native forecast changed")
    variants = {}
    for name, chosen in [("delay", pick_variant([t for t in trials if t[1] == 1.])),
                         ("delay_and_gain", pick_variant(trials))]:
        delay, strength, error = chosen
        predictions = {g: {d: np.log2(1 + strength * gains[g] * q).tolist() for d, q in v.items()}
                       for g, v in bases[delay].items()}
        variants[name] = dict(delay_half_minutes=delay, gain_multiplier=strength, train_mae=error,
                              predicted_log2=predictions)
    return dict(variants=variants, trials=trials, clocks=donor["minutes"], source_sha256=sha(SEALED),
                training_sha256=sha(TRAIN), plan_sha256=sha(PLAN), script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(RESULTS / "tgfb_smad_freiburg_delay_forecasts.json.gz", forecast())
