"""Score the frozen historical gene weights on four late TGFβ recipient datasets."""
from pathlib import Path
from statistics import mean
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def score_panel(records, weights, genes):
    errors = {}
    for gene in sorted(set(records) & set(genes)):
        response = mean(records[gene]["paired_log2"])
        prediction = records[gene]["prediction"]["sustained"]
        estimates = dict(constant=0., uniform_half=.5*prediction, donor_full=prediction, frozen_weights=weights[gene]*prediction)
        errors[gene] = {name:abs(v-response) for name,v in estimates.items()}
    require(errors, "No measurable RNA for prospective review")
    methods = next(iter(errors.values())).keys()
    return dict(mae={name:mean(row[name] for row in errors.values()) for name in methods}, by_gene=errors)


def review():
    rule = RESULTS/"rna_study_reliability_frozen.json"
    measured = RESULTS/"tgfb_sustained_rna_transfer.json.gz"
    frozen = RESULTS/"tgfb_sustained_rna_forecasts.json.gz"
    require(sha(rule) == "b505945eca83c199691c3d523eb29aecb7aaef21cf1a51a77fb74012bbdc19b6", "Historical weights changed")
    weights = read_json(rule)["weights"]
    targets, donor = read_json(measured), read_json(frozen)
    require(len(weights) == 89 and targets["forecast_sha256"] == sha(frozen), "Wrong late forecast or historical panel")
    scores = {}
    for study,clocks in targets["cohorts"].items():
        scores[study] = {}
        for clock,point in clocks.items():
            panels = {"all":list(weights), "historical":donor["historical"]}
            selected = {p:score_panel(point["records"], weights, genes) for p,genes in panels.items()}
            for label,primary in (("all","all89"),("historical","historical16")):
                for method,source in (("constant","constant"),("donor_full","sustained")):
                    require(abs(selected[label]["mae"][method]-point["panels"][primary]["mae"][source]) < 1.e-10,
                            "Independent scorer disagrees on the original enrollment")
            scores[study][clock] = selected
    require(set(scores) == {"Freiburg","Iowa","Boston","GSE122093"} and all(set(s) == {"48","72"} for s in scores.values()),
            "Missing late cohort or clock")
    external = {panel:{method:mean(scores[s][c][panel]["mae"][method] for s in ("Freiburg","Iowa","Boston") for c in ("48","72"))
                for method in scores["Boston"]["48"][panel]["mae"]} for panel in ("all","historical")}
    return dict(cohorts=scores, equal_external_study_clock_mae=external, source_sha256={p.name:sha(p) for p in (rule,frozen,measured,Path(__file__))})


if __name__ == "__main__":
    save(RESULTS/"rna_study_reliability_transfer.json.gz",review())
