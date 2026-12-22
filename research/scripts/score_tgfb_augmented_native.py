"""Compare the sealed thirteen-study native cell against the original Houston time course."""
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def summarize(records, members):
    errors, per_gene = {}, {}
    for day, clock in records.items():
        matched = {g:values for g,values in clock.items() if g in members}
        require(matched, "No observations in registered panel")
        values = [(abs(obs), abs(obs-parent), abs(obs-new)) for obs,parent,new in matched.values()]
        errors[day] = dict(zip(("constant","parent","augmented"), map(mean, zip(*values))))
        for gene,(constant,parent,augmented) in zip(matched,values):
            per_gene.setdefault(gene,[]).append((constant-parent, constant-augmented))
    return dict(eligible_by_day={d:len(members & point.keys()) for d,point in records.items()},
                by_day=errors,study_MAE={m:mean(row[m] for row in errors.values()) for m in ("constant","parent","augmented")},
                gene_gains={g:dict(zip(("parent","augmented"),map(mean,zip(*values)))) for g,values in per_gene.items()})


def score():
    sealed = RESULTS/"tgfb_augmented_native_forecast.json.gz"
    source = RESULTS/"tgfb_houston_rna_full.json.gz"
    candidate = read_json(sealed)["gene_forecasts"]
    measured = read_json(source)
    parent = measured["forecasts"]
    fit = read_json(RESULTS/"tgfb_lab_consensus_fit.json.gz")
    panels = {"all":set(fit["gains"]), "remainder":set(fit["remainder"]),
              "cross_validated_additions":{"ATM","BID","CDK2","RPTOR"}}
    outcomes = {}
    for method,contrast in measured["outcomes"].items():
        records = {}
        for day in ("1","2","3"):
            obs = contrast["days"][day]["observations"]
            records[day] = {g:(r["log2"], parent[day][g]["native_consensus"], candidate[day][g])
                            for g,r in obs.items() if g in fit["gains"]}
        outcomes[method] = {panel:summarize(records,members) for panel,members in panels.items()}
    return dict(outcomes=outcomes, forecast_sha256=sha(sealed), full_Houston_sha256=sha(source),
                primary_method="umi_whole_library_-1")


def reduced_comparison():
    reduced = RESULTS/"tgfb_rna_amplitude_forecast.json.gz"
    full = RESULTS/"tgfb_houston_rna_full.json.gz"
    require(sha(reduced) == "8030e79bc753c304f8127348cb068aec043b7df906c2ac27c2603023417f96c4",
            "Different frozen thirteen-study reduced forecast")
    forecast = read_json(reduced)
    hold = forecast["by_Grenoble_pM"]["160"]["Houston"]
    fit = read_json(RESULTS/"tgfb_lab_consensus_fit.json.gz")
    outcomes = {}
    for method,assay in read_json(full)["outcomes"].items():
        variants = {}
        for variant in forecast["variants"]:
            records = {d:{g:(r["log2"],hold[d][g]["parent"],hold[d][g][variant])
                          for g,r in assay["days"][d]["observations"].items() if g in fit["gains"]}
                       for d in ("1","2","3")}
            variants[variant] = {k:summarize(records,set(genes))["study_MAE"]["augmented"]
                                 for k,genes in (("all",fit["gains"]),("remainder",fit["remainder"]))}
        outcomes[method] = variants
    return dict(outcomes=outcomes,forecast_sha256=sha(reduced),full_Houston_sha256=sha(full))


if __name__ == "__main__":
    save(RESULTS/"tgfb_augmented_native_houston.json.gz",score())
    save(RESULTS/"tgfb_augmented_reduced_houston.json.gz",reduced_comparison())
