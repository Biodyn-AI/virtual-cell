"""Check the combination forecast against EGF alone and every subset of three physical culture blocks."""
from itertools import combinations
from math import isfinite
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_matched_transfer import CONFIRMED


def gain_in_every_subset(measured, prediction):
    require(len(measured)==3 and isfinite(prediction) and all(map(isfinite,measured)), "Need three paired cultures")
    gains = {}
    for size in (1,2,3):
        for blocks in combinations(range(3),size):
            observed=mean(measured[i] for i in blocks)
            gains[",".join(str(i+1) for i in blocks)]=abs(observed)-abs(observed-prediction)
    return gains


def review():
    source=RESULTS/"tgfb_egf_matched_rna_score.json.gz"
    results=read_json(source)
    studies={}
    for study,method in [("Gross","TPM"),("McLean","median_ratio"),("McLean_CPM","CPM")]:
        row=results["studies"]["McLean" if study.startswith("McLean") else study]["methods"][method]
        observations=row["measured"]["both_vs_EGF"]
        scores=row["scores"]["both_vs_EGF"]["delayed"]["500"]
        alone=row["scores"]["both_vs_PBS"]["delayed"]["500"]
        integr=read_json(RESULTS/"tgfb_egf_matched_delayed_tight.json.gz")
        egf=integr["arms"]["EGF_1.56_TGFB_0"]["log2_vs_vehicle"]
        summary={}
        for panel in ("all","historical","prior_three_lab"):
            genes=scores[panel]["genes"]
            gains={g:gain_in_every_subset(observations[g],v["predicted"]) for g,v in genes.items()}
            require(all(abs(gains[g]["1,2,3"]-genes[g]["gain"])<1e-9 for g in genes),"Full-panel forecast drifted")
            panel_gains={choice:mean(a[choice] for a in gains.values()) for choice in next(iter(gains.values()))}
            native_egf=mean(abs(v["observed"]-egf[g][-1]) for g,v in alone[panel]["genes"].items())
            summary[panel]=dict(subset_gain=panel_gains, genes=gains,
                gains_above_005_every_two_block_subset=[g for g,v in gains.items() if min(x for k,x in v.items() if k.count(",")==1)>.05],
                gains_above_005_every_single_block=[g for g,v in gains.items() if min(x for k,x in v.items() if "," not in k)>.05],
                combined_vs_PBS_native_EGF_only_mae=native_egf, combined_vs_PBS_model_mae=alone[panel]["model_mae"])
        studies[study]=summary
    common={}
    for metric in ("gains_above_005_every_two_block_subset","gains_above_005_every_single_block"):
        common[metric]={panel:sorted(set(studies["Gross"][panel][metric])&set(studies["McLean"][panel][metric]))
                        for panel in ("all","historical","prior_three_lab")}
    return dict(studies=studies, common=common, registered_subset=CONFIRMED, score_sha256=sha(source))


if __name__=="__main__":
    save(RESULTS/"tgfb_matched_culture_sensitivity.json.gz",review())
