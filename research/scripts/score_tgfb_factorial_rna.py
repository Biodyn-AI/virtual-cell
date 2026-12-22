"""Score the frozen EGF × TGFβ forecasts in the four held OSM arms."""
import argparse
from pathlib import Path
from statistics import mean

from forecast_tgfb_factorial_rna import FORECAST
from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha
from score_myc_late_rna import MYC
from score_tgfb_matched_transfer import mclean

SEAL = "da7754e63871b25459cff9ae1a12ec1c37eadad396478f02d78a292098eba2cf"
OSM_ARMS = {"PBS":"OSM", "EGF":"EGF_OSM", "TGFB":"OSM_TGFB", "both":"OSM_TGFB_EGF"}


def score_panel(observed, forecasts, roster):
    genes = sorted(set(observed) & set(forecasts) & set(roster))
    require(genes and all(len(observed[g]) == 3 for g in genes), "Incomplete RNA challenge")
    methods = {}
    for method in sorted(forecasts[genes[0]]):
        errors, gains = {}, {}
        for g in genes:
            actual = mean(observed[g])
            errors[g] = abs(forecasts[g][method]-actual)
            gains[g] = abs(actual)-errors[g]
        methods[method] = dict(mae=mean(errors.values()), gains_above_005=[g for g in genes if gains[g]>.05],
                               losses_above_005=[g for g in genes if gains[g]<-.05],
                               per_collection_mae=[mean(abs(forecasts[g][method]-observed[g][i]) for g in genes)
                                                   for i in range(3)])
    return dict(genes=genes, methods=methods)


def assess(directory):
    require(sha(FORECAST) == SEAL, "Forecast changed after registration")
    forecast = read_json(FORECAST)
    panels = forecast["panels"]
    registry = read_json(REG)["genes"]
    roster = {g:registry[g] for g in panels["all"]}
    roster["MYC"] = {"id": MYC}
    readings, evidence = mclean(directory, roster, source_arms=OSM_ARMS)
    require(len(set(evidence["columns"])) == 12 and all("_OSM" in col for col in evidence["columns"]),
            "Expected only the 12 OSM treatment libraries")
    scored = {}
    for norm, response in readings.items():
        scored[norm] = {}
        for endpoint, contrast in (("incremental","both_vs_EGF"), ("interaction","interaction")):
            observations = response["measured"][contrast]
            predictions = forecast["forecasts"][norm][endpoint]
            scored[norm][endpoint] = dict(observed=observations, panels={
                name:score_panel(observations, predictions, genes) for name,genes in panels.items()})
    return dict(forecast_sha256=SEAL, input=evidence, results=scored,
                size_factors={norm:v["size_factors"] for norm,v in readings.items()}, reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    args = parser.parse_args()
    save(RESULTS/"tgfb_factorial_rna_osm_transfer.json.gz", assess(args.source_directory))
