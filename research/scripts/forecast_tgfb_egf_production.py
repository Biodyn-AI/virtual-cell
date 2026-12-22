"""Fit two bounded coexposure RNA-production laws at 24 h and predict 48 h."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from fit_erk_rna_response import background
from forecast_tgfb_smad_rna import exponential_response, smad_signals
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import SEALED, SEAL
from simulate_mcf10a_tgfb_response import transcription_model
from vhcell.rna_regulation_profiles import build_research_profile

FORECAST = RESULTS / "tgfb_egf_production_forecast.json.gz"
PLAN = ROOT / "docs/TGFB_EGF_PRODUCTION_PLAN.md"


def effective_signal(activity, mode):
    require(mode in ("direct", "persistent"), "Unknown signal persistence")
    return activity if mode == "direct" else np.maximum.accumulate(activity)


def production_gain(log_change, response):
    require(np.isfinite(log_change) and 0 < response <= 1.0000001, "Invalid transcription response")
    return float(np.clip(np.expm1(log_change*np.log(2))/response, -.95, 3.))


def forecast(archive):
    require(sha(SEALED) == SEAL, "Published driver settings changed")
    donor = read_json(SEALED)
    matched = RESULTS / "tgfb_egf_matched_rna_score.json.gz"
    training = read_json(matched)["studies"]["Gross"]["methods"]["TPM"]["measured"]["both_vs_EGF"]
    step = donor["step_minutes"]
    signals = smad_signals(archive, step, (0., 100., 500.), end_minutes=2880)
    first_day = int(1440/step)
    for dose in (0., 100.):
        require(np.allclose(signals[dose][:first_day+1], donor["ratios"][str(dose)], rtol=1e-7, atol=1e-9),
                "First 24 hours no longer replay the published signal")
    activity = np.clip((signals[500.]-signals[0.])/donor["donor_max_excess"], 0, 1)
    half_lives = {g:r["half_minutes"] for g,r in donor["genes"].items()}
    half_lives["MYC"] = 48.
    parent, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    programs = {}
    for mode in ("direct", "persistent"):
        signal = effective_signal(activity, mode)
        genes = {}
        for gene, half in sorted(half_lives.items()):
            response = exponential_response(signal, half, step)
            signed = mean(training[gene]) if gene in training else None
            gain = production_gain(signed, response[first_day]) if signed is not None else 0.
            days = np.array([response[first_day], response[-1]])
            native_gain = donor["genes"][gene]["gain"] if gene != "MYC" else -.95
            genes[gene] = dict(gain=gain, half_minutes=half, donor_log2=signed,
                               log2_days=np.log2(1 + gain*days).tolist(),
                               original_gain_log2_days=np.log2(1 + native_gain*days).tolist())
        xml, births = transcription_model(parent, genes)
        programs[mode] = dict(genes=genes, edited_births=births, sbml_sha256=sha256(xml.encode()).hexdigest())
    return dict(programs=programs, step_minutes=step, instantaneous_signal=activity.tolist(),
                clock_minutes=[1440,2880], dose_pM=500, source_sha256={p.name:sha(p) for p in
                (archive, SEALED, matched, PLAN, Path(__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("smad_archive", type=Path)
    args = cli.parse_args()
    save(FORECAST, forecast(args.smad_archive))
