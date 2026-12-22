"""Rebuild equal-gene comparisons from archived trajectories and experimental scores."""
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from score_broad_rna_transfer import aggregate, error_scores

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    body = (RESULTS / name).read_bytes()
    return json.loads(gzip.decompress(body) if name.endswith(".gz") else body)


def timecourse_errors(cohort, original, observations):
    # Use the original per-gene errors and exactly the same observations to score the mixture.
    mixed = read(f"mixed_broad_{cohort.lower()}.json.gz")["models"]["mixed_promoters"]
    scores = {}
    for gene, previous in original.items():
        extra = error_scores(observations[gene], {"mixed_promoters": mixed[gene]["rna_fold"]})
        if not math.isclose(extra["no_change"], previous["no_change"], abs_tol=1e-12):
            raise ValueError(f"Constant baseline or schedule differs for {cohort} {gene}")
        scores[gene] = {**previous, **extra}
    return aggregate(scores, list(original))


def main():
    cohorts = {}
    training = read("broad_rna_promoter_fit.json")
    observed = read("gse69822_regulated_rna_module_impact.json")["genes"]
    erk = read("erk_broad_gse69822.json")["models"]["erk_gene_gain"]
    logged = {g: list(map(math.log2, observed[g]["observed_fold"])) for g in training["genes"]}
    original = {}
    for gene, row in training["per_gene"].items():
        original[gene] = error_scores(logged[gene], {"erk_gene_gain": erk[gene]["rna_fold"],
                                                     "pooled_promoters": row["candidate_fold"]})
        original[gene]["selected"] = row["selected_mae_log2"]
        assert math.isclose(original[gene]["pooled_promoters"], row["candidate_mae_log2"], abs_tol=1e-12)
    cohorts["GSE69822"] = timecourse_errors("GSE69822", original, logged)

    for cohort, subsets in [("GSE6784", ["new_genes", "all_eligible"]), ("GSE254479", ["all_eligible"])]:
        source = read(f"broad_rna_{cohort.lower()}_score.json.gz")
        for subset in subsets:
            registered = source["summaries"][subset]
            obs = {g: source["genes"][g]["observed_log2"] for g in registered["genes"]}
            scores = {g: source["genes"][g]["mae"] for g in registered["genes"]}
            summary = timecourse_errors(cohort, scores, obs)
            assert all(math.isclose(summary["mae"][n], v, abs_tol=1e-12) for n, v in registered["mae"].items())
            cohorts[f"{cohort}_{subset}"] = summary

    source = read("broad_rna_score_gse282654.json.gz")["genes"]
    mixed = read("mixed_broad_gse282654.json.gz")["models"]["mixed_promoters"]
    late = {}
    for gene, row in source.items():
        error = abs(math.log2(mixed[gene]["rna_fold"][-1]) - row["observed_log2"])
        late[gene] = {**row["absolute_error_log2"], "mixed_promoters": error}
    cohorts["GSE282654"] = aggregate(late, list(late))
    # Descriptive sensitivity excludes genes with fewer than ten normalized counts per arm on average.
    abundant = [g for g, row in source.items() if min(mean(row["normalized_samples"][:3]),
                                                       mean(row["normalized_samples"][3:])) >= 10]
    cohorts["GSE282654_above_ten"] = aggregate(late, abundant)
    for cohort in ("GSE53405", "GSE24391"):
        cohorts[cohort] = read(f"broad_rna_{cohort.lower()}_score.json.gz")["primary"]
    report = dict(metric="Mean across genes of their mean absolute log2 fold errors",
                  evaluation={"development": ["GSE69822"],
                              "prospective_for_original_arms_retrospective_for_mixed": ["GSE6784", "GSE254479", "GSE282654"],
                              "prospective_for_all_arms": ["GSE53405", "GSE24391"]}, cohorts=cohorts)
    (RESULTS / "broad_rna_cross_cohort_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
