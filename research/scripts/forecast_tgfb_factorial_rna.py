"""Freeze TGFβ-on-EGF and EGF × TGFβ responses before examining the OSM factorial."""
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from score_tgfb_matched_transfer import model_contrasts
from score_tgfb_smad_rna import SEALED

PLAN = ROOT / "docs/TGFB_FACTORIAL_RNA_PLAN.md"
FORECAST = RESULTS / "tgfb_factorial_rna_forecast.json.gz"


def forecast():
    prior_path = RESULTS/"tgfb_egf_matched_rna_score.json.gz"
    model_path = RESULTS/"tgfb_myc_finite_withdrawal_direct_tight.json.gz"
    prior, model, donor = map(read_json, (prior_path, model_path, SEALED))
    require(model["minutes"][-1] == 1440 and model["conditioning_minutes"] == 1080,
            "Unexpected model preparation or time")
    panel = list(donor["genes"])
    genes = [*panel, "MYC"]
    native = model_contrasts(model, genes, 500)
    gross = prior["studies"]["Gross"]["methods"]["TPM"]["measured"]["both_vs_EGF"]
    buffered = {}
    for norm, group in prior["studies"]["McLean"]["methods"].items():
        measured = group["measured"]
        incremental, interaction = {}, {}
        for g in genes:
            if g not in gross or g not in measured["both_vs_EGF"]:
                continue
            incremental[g] = dict(constant=0., native=native["both_vs_EGF"][g],
                                  gross=mean(gross[g]), no_osm=mean(measured["both_vs_EGF"][g]))
            interaction[g] = dict(constant=0., native=native["interaction"][g],
                                  gross_minus_native_alone=mean(gross[g])-native["TGFB_vs_PBS"][g],
                                  no_osm=mean(measured["interaction"][g]))
        buffered[norm] = dict(incremental=incremental, interaction=interaction)
    return dict(forecasts=buffered, panels=dict(all=panel, historical=donor["historical"], MYC=["MYC"]),
                sources={p.name:sha(p) for p in (prior_path, model_path, SEALED, PLAN, Path(__file__))})


if __name__ == "__main__":
    save(FORECAST, forecast())
