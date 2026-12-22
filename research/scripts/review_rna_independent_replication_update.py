"""Count new laboratory-level wins for the formerly flat RNAs and score four frozen revisions."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from score_tgfb_berkeley_eight_day import observed as berkeley_contrast

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def average_clocks(clocks):
    genes = sorted(set().union(*(point.keys() for point in clocks)))
    return {g:mean(point[g] for point in clocks if g in point) for g in genes}


def lab_votes(previous, transfers):
    genes = {}
    for gene, earlier in previous.items():
        require(not (earlier.keys() & transfers.keys()), "Laboratory double-counted")
        gains = {**earlier, **{lab:record[gene] for lab,record in transfers.items() if gene in record}}
        genes[gene] = dict(study_gains=gains, eligible_studies=len(gains),
                           wins=sum(x>.05 for x in gains.values()), losses=sum(x<-.05 for x in gains.values()),
                           equal_study_gain=mean(gains.values()) if gains else None)
    return dict(genes=genes, replicated=sorted(g for g,v in genes.items() if v["wins"]>=2),
                replicated_without_loss=sorted(g for g,v in genes.items() if v["wins"]>=2 and not v["losses"]),
                net_positive=sorted(g for g,v in genes.items() if v["eligible_studies"] and v["equal_study_gain"]>0))


RELATED_ASSAYS = {"McLean_related":{"McLean_OSM","tagged_OSM_EGF"},
                  "Darmstadt_related":{"Benary","Bohn_quiescent_TGF"}}


def pool_related_assays(history):
    combined_names = set.union(*RELATED_ASSAYS.values())
    grouped = {}
    for gene, studies in history.items():
        separate = {name:v for name,v in studies.items() if name not in combined_names}
        for group, assays in RELATED_ASSAYS.items():
            shared = [v for name,v in studies.items() if name in assays]
            if shared:
                separate[group] = mean(shared)
        grouped[gene] = separate
    return grouped

def gain(observed, predicted):
    return abs(observed)-abs(observed-predicted)


def error_headroom(measurements):
    """Average per-clock attainable gains over the clocks with observed expression."""
    by_gene = defaultdict(list)
    for clock in measurements:
        for gene, pair in clock.items():
            by_gene[gene].append(pair)
    # The best prediction inside [-abs(p), abs(p)] is the clipped observation.
    # This oracle uses the outcome and is only an upper bound on a realizable model.
    return {gene: dict(clocks=len(pairs), achieved=mean(gain(y, p) for y, p in pairs),
                       sign_and_shrink_ceiling=mean(min(abs(y), abs(p)) for y, p in pairs),
                       perfect_ceiling=mean(abs(y) for y, _ in pairs))
            for gene, pairs in by_gene.items()}


def correction_score(observations, base, revision):
    changed = set(revision["changed"])
    panels = {"all":set(base["gains"]), "remainder":set(base["remainder"]), "changed":changed}
    clocks = {}
    for day, observed in observations.items():
        point = {}
        for label, members in panels.items():
            eligible = sorted(set(observed)&members)
            if not eligible:
                continue
            point[label] = dict(genes=eligible,constant=mean(abs(observed[g]) for g in eligible),
                old=mean(abs(observed[g]-base["reduced"][day][g]) for g in eligible),
                revised=mean(abs(observed[g]-revision["reduced"][day][g]) for g in eligible))
        clocks[day] = point
    pooled = {}
    for label in panels:
        eligible = [p[label] for p in clocks.values() if label in p]
        if eligible:
            pooled[label] = {k:mean(p[k] for p in eligible) for k in ("constant","old","revised")}
    return dict(by_day=clocks, mean_MAE=pooled)


def review(houston_path):
    sources = {}
    def load(path):
        sources[path.name] = sha(path)
        return read_json(path)
    history = load(RESULTS/"rna_replication_nine_studies.json.gz")["per_gene_study_gains"]
    base = load(RESULTS/"tgfb_lab_consensus_fit.json.gz")
    revised = load(RESULTS/"tgfb_two_study_remainder_forecast.json.gz")
    require(sources["tgfb_two_study_remainder_forecast.json.gz"] ==
            "5e050cdf2efb394046043ffe282e56c2ec9734f87a40e4be31b143543980da10","Changed frozen revision")
    florida = load(RESULTS/"tgfb_lab_consensus_independent.json.gz")["studies"]["Florida"]["6"]["records"]
    grenoble = load(RESULTS/"tgfb_grenoble_array_transfer.json.gz")["primary"]["records"]
    riken = load(RESULTS/"tgfb_riken_dose_transfer.json.gz")["records"]
    full, reduced, robust, headroom = {}, {}, {}, {}
    for lab, records, alternative in (("Florida",florida,"omit"),("Grenoble",grenoble,"passage_log2")):
        headroom[lab] = error_headroom([{g:(r["observed"],r["prediction"]["native_consensus"])
                                         for g,r in records.items() if g in history}])
        full[lab] = {g:r["gain"]["native_consensus"] for g,r in records.items() if g in history}
        reduced[lab] = {g:r["gain"]["reduced_consensus"] for g,r in records.items() if g in history}
        robust[lab] = {g:min([full[lab][g],*[gain(y,r["prediction"]["native_consensus"]) for y in r[alternative]]])
                       for g,r in records.items() if g in history}
    for variant, target in (("gated",full),("ungated",reduced)):
        target["RIKEN"] = average_clocks([{g:gain(r["observed"],r[variant]) for g,r in point.items()}
                                         for point in riken["CPM"]["vehicle"].values()])
    headroom["RIKEN"] = error_headroom([{g:(r["observed"],r["gated"]) for g,r in point.items() if g in history}
                                       for point in riken["CPM"]["vehicle"].values()])
    alternate = average_clocks([{g:gain(r["observed"],r["gated"]) for g,r in p.items()}
                                for p in riken["median_ratio"]["vehicle"].values()])
    robust["RIKEN"] = {g:min(v,alternate[g]) for g,v in full["RIKEN"].items() if g in alternate}
    berkeley = load(RESULTS/"tgfb_berkeley_eight_day_transfer.json.gz")
    forecasts_b = load(RESULTS/"tgfb_berkeley_eight_day_forecast.json.gz")["predictions"]
    b_primary = berkeley["primary"]["values"]
    full["Berkeley"] = {g:gain(y,forecasts_b[g]["prior_16pM"]) for g,y in b_primary.items()}
    headroom["Berkeley"] = error_headroom([{g:(y,forecasts_b[g]["prior_16pM"]) for g,y in b_primary.items() if g in history}])
    reduced["Berkeley"] = {g:gain(y,forecasts_b[g]["prior_saturated"]) for g,y in b_primary.items()}
    alternatives = [berkeley[k]["values"] for k in ("experiment_two","matched_22","matched_23","unique_probe_suffix")]
    probes = {g:{p:np.asarray(row) for p,row in probe_rows.items()} for g,probe_rows in berkeley["probes"].items()}
    alternatives.extend(berkeley_contrast(probes,[k for k in range(3) if k!=ctrl],
                                           [k for k in range(3,7) if k!=treated])
                        for ctrl in range(3) for treated in range(3,7))
    robust["Berkeley"] = {g:min(gain(row[g],forecasts_b[g]["prior_16pM"]) for row in [b_primary,*alternatives])
                         for g in set(b_primary).intersection(*(row.keys() for row in alternatives))}
    score_revision = {"Grenoble":correction_score({"3":{g:r["observed"] for g,r in grenoble.items()}},base,revised)}
    score_revision["Berkeley"] = correction_score({"8":b_primary},base,revised)
    if houston_path:
        houston = load(houston_path)
        outcomes = houston["outcomes"]
        # Later Houston clocks rely on a control excluded by the original authors.
        def days(method):
            return {d:point["observations"] for d,point in outcomes[method]["days"].items() if d in ("1","2","3")}
        def houston_gains(method, model):
            return average_clocks([{g:gain(r["log2"],houston["forecasts"][d][g][model])
                for g,r in obs.items() if g in history} for d,obs in days(method).items()])
        primary = "umi_whole_library_-1"
        full["Houston"] = houston_gains(primary,"native_consensus")
        headroom["Houston"] = error_headroom([{g:(r["log2"],houston["forecasts"][d][g]["native_consensus"])
                                               for g,r in obs.items() if g in history} for d,obs in days(primary).items()])
        reduced["Houston"] = houston_gains(primary,"reduced_consensus")
        sensitivity = [houston_gains(f"umi_{normalization}_{omit}","native_consensus")
                       for normalization in ("whole_library","median_ratio") for omit in (-1,0,1,2,3)]
        robust["Houston"] = {g:min(s[g] for s in sensitivity)
                             for g in set(full["Houston"]).intersection(*(s.keys() for s in sensitivity))}
        for method in (primary,"umi_median_ratio_-1"):
            observed = {d:{g:r["log2"] for g,r in obs.items()} for d,obs in days(method).items()}
            score_revision["Houston_"+method] = correction_score(observed,base,revised)
    native_forecast = load(RESULTS/"tgfb_riken_native_dose_forecast.json.gz")["predicted"]
    native_same = dict(full)
    native_same["Berkeley"] = {g:gain(y,forecasts_b[g]["native_saturated"]) for g,y in b_primary.items()}
    # The identical full-strength study law is also evaluated at lower doses where it is a mismatch.
    native_same["RIKEN"] = average_clocks([{g:gain(r["observed"],native_forecast["200"][g]) for g,r in point.items()}
                                          for point in riken["CPM"]["vehicle"].values()])
    empty = {g:{} for g in history}
    for study, records in headroom.items():
        require(all(abs(record["achieved"]-full[study][g]) < 1.e-10 for g,record in records.items()),
                "Retrospective calculation must reproduce the prespecified gains in "+study)
    earlier = lab_votes(history,{})
    combined = lab_votes(history, full)
    concurrent = {name:records for name,records in full.items() if name != "Houston"}
    without_one = {omitted:lab_votes(history,{s:r for s,r in concurrent.items() if s != omitted})["replicated"]
                   for omitted in concurrent}
    return dict(previous_replicated=earlier["replicated"], updated=combined, lab_gains=full,
        diagnostic_error_headroom=headroom,
        additional_genes=sorted(set(combined["replicated"])-set(earlier["replicated"])),
        historical_plus_new_concurrent_controls=lab_votes(history,concurrent),
        leave_one_new_concurrent_study_out=without_one,
        related_assay_rosters={g:sorted(v) for g,v in RELATED_ASSAYS.items()},
        historical_related_assays_pooled=dict(historical=lab_votes(pool_related_assays(history),{}),
                plus_new_concurrent=lab_votes(pool_related_assays(history),concurrent),
                plus_all_receivers=lab_votes(pool_related_assays(history),full)),
        new_concurrent_controls_only=lab_votes(empty,concurrent),
        new_labs_only=lab_votes(empty,full), unmodified_reduced_across_new_labs=lab_votes(empty,reduced),
        unmodified_native_across_new_labs=lab_votes(empty,native_same),
        sensitivity_minimum_new_labs=lab_votes(empty,robust), revised_four_genes=score_revision,
        source_sha256=sources, plan_sha256=sha(RESULTS.parent/"docs/RNA_INDEPENDENT_REPLICATION_UPDATE_PLAN.md"),
        Berkeley_enrollment_sha256=sha(RESULTS.parent/"docs/RNA_INDEPENDENT_REPLICATION_BERKELEY.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--houston",type=Path,default=RESULTS/"tgfb_houston_rna_full.json.gz",
                       help="Full Houston read reconstruction to include")
    scope.add_argument("--concurrent-only",dest="houston",action="store_const",const=None,
                       help="Only the four new experiments with concurrent controls")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    default_name = "rna_independent_replication_update" if args.houston else "rna_replication_concurrent_programs"
    save(args.output or RESULTS/(default_name+".json.gz"),review(args.houston))
