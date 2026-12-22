"""Compare correctly assigned per-gene predictions with common and reassigned forecasts."""
import argparse
from pathlib import Path

import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def common_genes(studies, panel):
    return sorted(set(panel).intersection(*(clock.keys() for assay in studies.values() for clock in assay)))


def identity_metrics(observed, forecasts, orders):
    """Each row permutes whole gene trajectories identically in every receiving study."""
    require(len(observed) == len(forecasts) and len(observed) > 0, "Study count mismatch")
    reference = [np.abs(assay).mean(axis=0) for assay in observed]
    study_errors = []
    study_wins = []
    for actual, predicted, baseline in zip(observed, forecasts, reference):
        permuted = predicted[:, orders].transpose(1, 0, 2)
        errors = np.abs(actual[None, :, :] - permuted).mean(axis=1)
        study_errors.append(errors.mean(axis=1))
        study_wins.append((baseline[None, :] - errors) > .05)
    return dict(error=np.mean(study_errors, axis=0), by_study=np.stack(study_errors, axis=1),
                replicated=(np.sum(study_wins, axis=0) >= 2).sum(axis=1))


def compare(studies, panel):
    genes = common_genes(studies, panel)
    require(len(genes) >= 2, "Insufficient completely measured genes")
    arrays = [np.array([[clock[g] for g in genes] for clock in clocks]) for clocks in studies.values()]
    observed, forecasts = [v[:, :, 0] for v in arrays], [v[:, :, 1] for v in arrays]
    identity = np.arange(len(genes))[None, :]
    matched = identity_metrics(observed, forecasts, identity)
    controls = {"constant":[np.zeros_like(f) for f in forecasts],
                "common":[np.broadcast_to(np.median(f, axis=1, keepdims=True), f.shape) for f in forecasts]}
    outcomes = {"matched":matched, **{name:identity_metrics(observed, candidate, identity)
                                     for name,candidate in controls.items()}}
    random = np.random.default_rng(20261126)
    null = []
    for _ in range(100):
        orders = np.stack([random.permutation(len(genes)) for _ in range(100)])
        null.append(identity_metrics(observed, forecasts, orders))
    errors = np.concatenate([r["error"] for r in null])
    wins = np.concatenate([r["replicated"] for r in null])
    probabilities = [.025, .5, .975]
    summary = {name:dict(error=r["error"][0], replicated=int(r["replicated"][0]),
                         by_study=dict(zip(studies, r["by_study"][0])))
               for name,r in outcomes.items()}
    individual = np.concatenate([r["by_study"] for r in null])
    return dict(genes=genes, missing=sorted(set(panel)-set(genes)), comparisons=summary,
                reassignments=len(errors), quantiles=probabilities,
                null_errors=np.quantile(errors, probabilities).tolist(),
                null_replicated=np.quantile(wins, probabilities, method="inverted_cdf").tolist(),
                null_per_study={s:np.quantile(individual[:, j], probabilities).tolist() for j,s in enumerate(studies)},
                permuted_with_error_at_most_matched=int((errors <= matched["error"][0]).sum()),
                permuted_with_wins_at_least_matched=int((wins >= matched["replicated"][0]).sum()))


def review(houston_path):
    sources = {}
    def load(path):
        sources[path.name] = sha(path)
        return read_json(path)
    base = load(RESULTS/"tgfb_lab_consensus_fit.json.gz")
    studies = {}
    florida = load(RESULTS/"tgfb_lab_consensus_independent.json.gz")["studies"]["Florida"]["6"]["records"]
    grenoble = load(RESULTS/"tgfb_grenoble_array_transfer.json.gz")["primary"]["records"]
    for study, rows in (("Florida",florida), ("Grenoble",grenoble)):
        studies[study] = [{g:(r["observed"], r["prediction"]["native_consensus"]) for g,r in rows.items()}]
    riken = load(RESULTS/"tgfb_riken_dose_transfer.json.gz")["records"]["CPM"]["vehicle"]
    studies["RIKEN"] = [{g:(r["observed"], r["gated"]) for g,r in rows.items()} for rows in riken.values()]
    berkeley = load(RESULTS/"tgfb_berkeley_eight_day_transfer.json.gz")["primary"]["values"]
    prior = load(RESULTS/"tgfb_berkeley_eight_day_forecast.json.gz")["predictions"]
    studies["Berkeley"] = [{g:(v, prior[g]["prior_16pM"]) for g,v in berkeley.items()}]
    panels = {"all":base["gains"], "remainder":base["remainder"]}
    comparisons = {"concurrent":{name:compare(studies,panel) for name,panel in panels.items()}}
    if houston_path:
        experiment = load(houston_path)
        daily = experiment["outcomes"]["umi_whole_library_-1"]["days"]
        studies["Houston"] = [{g:(row["log2"], experiment["forecasts"][day][g]["native_consensus"])
                               for g,row in daily[day]["observations"].items()} for day in ("1","2","3")]
        comparisons["including_time_zero_control"] = {name:compare(studies,panel) for name,panel in panels.items()}
    return dict(outcomes=comparisons, source_sha256=sources, plan_sha256=sha(RESULTS.parent/"docs/RNA_GENE_IDENTITY_CONTROL_PLAN.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--houston", type=Path, default=RESULTS/"tgfb_houston_rna_full.json.gz")
    scope.add_argument("--concurrent-only", dest="houston", action="store_const", const=None)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    default_name = "rna_gene_identity_control" if options.houston else "rna_gene_identity_concurrent"
    save(options.output or RESULTS/(default_name+".json.gz"), review(options.houston))
