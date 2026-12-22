"""Update Houston's single vote with the native thirteen-study forecast sealed before full-depth scoring."""
from review_rna_independent_replication_update import lab_votes, pool_related_assays
from score_flat90_transfer import RESULTS, read_json, require, save, sha


def updated_census(history, previous, candidate):
    require(previous["Houston"].keys() == candidate.keys(), "Different gene eligibility for Houston")
    earlier = lab_votes(history,previous)
    updated = lab_votes(history,{**previous,"Houston":candidate})
    return dict(updated=updated,previous_replicated=earlier["replicated"],
                newly_replicated=sorted(set(updated["replicated"])-set(earlier["replicated"])),
                lost=sorted(set(earlier["replicated"])-set(updated["replicated"])))


def review():
    history = RESULTS/"rna_replication_nine_studies.json.gz"
    census = RESULTS/"rna_independent_replication_update.json.gz"
    houston = RESULTS/"tgfb_augmented_native_houston.json.gz"
    forecasts = read_json(houston)
    require(forecasts["forecast_sha256"] == "c7c7c791f122d26bcba1efe517365e5759abf607a7f363e46f0b9681ea9c25ca",
            "Different frozen native Houston projection")
    previous = read_json(census)["lab_gains"]
    earlier = read_json(history)["per_gene_study_gains"]
    scenarios = {}
    for name, experiment in forecasts["outcomes"].items():
        gains = {g:r["augmented"] for g,r in experiment["all"]["gene_gains"].items()}
        # Technical sensitivity panels can differ; only replace a primary vote for a shared gene.
        if gains.keys() != previous["Houston"].keys():
            gains = {g:gains[g] for g in previous["Houston"] if g in gains}
            used = {**previous,"Houston":{g:previous["Houston"][g] for g in gains}}
        else:
            used = previous
        scenarios[name] = {label:updated_census(prior,used,gains)
                           for label,prior in (("study",earlier),("shared_program",pool_related_assays(earlier)))}
    return dict(primary=forecasts["primary_method"],scenarios=scenarios,source_sha256={p.name:sha(p) for p in (history,census,houston)})


if __name__ == "__main__":
    save(RESULTS/"rna_augmented_sequential_replication.json.gz",review())
