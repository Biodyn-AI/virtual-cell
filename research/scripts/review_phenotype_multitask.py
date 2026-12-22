"""Score the added TGFβ effect within three matched mitogen backgrounds."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean
from phenotype_multitask import digest, summarize_scores


PAIRS = (("EGF", "EGF_TGFB"), ("OSM", "OSM_TGFB"), ("EGF_OSM", "EGF_OSM_TGFB"))


def incremental_errors(observed, forecast, pairs=PAIRS):
    increments = {}
    methods = {}
    for background, treatment in pairs:
        if observed[treatment].keys() != observed[background].keys():
            raise ValueError("Missing matched replicate in an increment")
        increments[background] = {rep: value - observed[background][rep] for rep,value in observed[treatment].items()}
        methods[background] = {"same_background": 0., "donor_increment": forecast[treatment] - forecast[background]}
    return summarize_scores(increments, methods)


def review(directory):
    names = ["phenotype_multitask_scores.json", "phenotype_multitask_forecast.json",
             "spatial_phenotype_multitask_scores.json.gz", "spatial_phenotype_multitask_forecast.json"]
    counts, count_forecast, spatial, spatial_forecast = [
        json.loads((gzip.decompress if name.endswith(".gz") else bytes)((directory/name).read_bytes())) for name in names]
    report = {}
    for modality, outcome, predictions, method in (
        ("count", counts["McLean"], count_forecast["McLean_count"], "shared"),
        ("spacing", spatial["scores"]["raw"]["baseline_adjusted"], spatial_forecast["predicted"]["raw"], "density_and_arrangement"),
        ("organization", spatial["scores"]["normalized"]["baseline_adjusted"], spatial_forecast["predicted"]["normalized"], "shared"),
    ):
        seeded = {arm: rec[method] for arm,rec in predictions.items()}
        observations = {}
        for group in ("same_plate", "different_plate", "EGF" if modality != "count" else "previous_EGF"):
            observations.update(outcome[group]["observed"])
        for base, arm in PAIRS:
            for rep, plate in spatial["field_medians"][base].items():
                if plate["plate"] != spatial["field_medians"][arm][rep]["plate"]:
                    raise ValueError("TGF increment crosses plates")
        incremental = incremental_errors(observations, seeded)
        main = outcome["same_plate"]["observed"]
        arms = {arm: mean(abs(y) - abs(seeded[arm] - y) for y in replicates.values())
                for arm, replicates in main.items()}
        replicates = {rep: mean(abs(main[arm][rep]) - abs(seeded[arm] - main[arm][rep]) for arm in main)
                      for rep in next(iter(main.values()))}
        report[modality] = {"paired_TGFB_increment": incremental, "gain_over_zero_in_primary_arms": arms,
                            "gain_over_zero_in_primary_plates": replicates}
    return {"source_sha256": {name: digest(directory/name) for name in names}, "review": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(review(parser.parse_args().results), indent=2, sort_keys=True, allow_nan=False))
