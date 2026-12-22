"""Score the RIKEN daily-medium sensitivity and audit finite coupling and growth-factor exposures."""
from math import log2
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_six_day_native import compare_grades
from simulate_tgfb_riken_medium import FRESH, PLAN

DOSES = (200,400,800)
OUT = RESULTS/"tgfb_riken_renewed_medium_review.json.gz"


def panel_errors(measured, candidates, original, renewed):
    genes = sorted(set(candidates) & set(measured))
    require(genes and set(genes)<=original.keys() and set(genes)<=renewed.keys(), "Missing eligible model prediction")
    errors = {key:[] for key in ("constant","reduced","original_medium","renewed_medium")}
    for g in genes:
        observed = measured[g]["observed"]
        values = (0.,measured[g]["gated"],original[g],renewed[g])
        for key,predicted in zip(errors,values,strict=True):
            errors[key].append(abs(observed-predicted))
    return dict(n=len(genes),**{key:mean(numbers) for key,numbers in errors.items()})


def supported_minutes(runs):
    # A terminal event adds an irregular time to the funding output. Only common
    # scheduled samples carry directly comparable signaling and metabolic states.
    supported = set(runs[0]["minutes"])
    for run in runs:
        supported.intersection_update(run["minutes"])
        for arm in run["arms"].values():
            supported.intersection_update(arm["audit"]["metabolic_minutes"])
    return sorted(supported)


def review():
    filenames = ["tgfb_riken_renewed_medium_tight","tgfb_riken_renewed_medium_standard",
                 "tgfb_fourteen_day_native_consensus_emt_myc_200pM_tight","tgfb_lab_consensus_fit",
                 "tgfb_riken_dose_transfer","tgfb_riken_native_dose_transfer"]
    paths = [RESULTS/(name+".json.gz") for name in filenames]
    tight,standard,original,fit,measured,held_myc = map(read_json,paths)
    clocks = supported_minutes([tight,standard,original])
    audit = {"last_common_minutes":clocks[-1],"reserve_crossing_minutes":{
        label:{a:v["audit"]["reserve_crossing_minutes"] for a,v in run["arms"].items()}
        for label,run in zip(("tight","standard","original"),(tight,standard,original),strict=True)}}
    source = {p.name:sha(p) for p in paths}
    require(all(r["plan_sha256"]==sha(PLAN) and r["code_sha256"]==sha(Path(__file__).with_name("simulate_tgfb_riken_medium.py"))
                and r["medium_nM"]==FRESH and r["gate"]==1 and r["RIKEN_pM"]==list(DOSES)
                and r["native_births"]==original["native_births"] and r["chain_costs"]==original["chain_costs"]
                and r["ledger_sha256"]==original["ledger_sha256"] for r in (tight,standard)),"Unmatched medium, model, or ledger")
    if clocks[-1] != 20160:
        return dict(audit=audit,source_sha256=source,status="14-day coupled endpoint unavailable")
    audit.update(compare_grades(tight,standard))
    renewed = {g:t[-1] for g,t in tight["rna_log2"].items()}
    previous = {g:t[-1] for g,t in original["rna_log2"].items()}
    outcomes = {}
    for method,record in measured["records"].items():
        doses = {}
        for d in DOSES:
            observation = record["vehicle"][f"0_to_{d}"]
            y = held_myc["outcomes"][method]["doses"][str(d)]["MYC_observed"]
            panels = {name:panel_errors(observation,genes,previous,renewed)
                      for name,genes in (("all",fit["gains"]),("historical",fit["historical"]),("remainder",fit["remainder"]))}
            panels["MYC"] = dict(n=1,constant=abs(y),original_medium=abs(y-previous["MYC"]),
                                 renewed_medium=abs(y-renewed["MYC"]))
            doses[d] = panels
        # Each dose is a contrast sharing the same control and experimental cohort.
        pooled = {panel:{key:mean(row[panel][key] for row in doses.values()) for key in scores if key!="n"}
                  for panel,scores in doses[200].items()}
        outcomes[method] = dict(doses=doses,means_across_doses=pooled)
    chemistry = {}
    for arm,profile in tight["arms"].items():
        original_arm = original["arms"][arm]
        exchanges = profile["free_ligand_before_exchanges"]
        require([e["day"] for e in exchanges]==list(range(14)),"Missing medium exchange")
        chemistry[arm] = dict(
            max_pre_exchange_depletion_nM={g:max(abs(e["pre_nM"][g]-FRESH[g]) for e in exchanges) for g in ("E","INS")},
            final_M={g:{name:sample["metabolic_states"][-1][tight["state_names"].index(g)]
                        for name,sample in (("renewed",profile),("original",original_arm))}
                     for g in ("ATP","NTP","Phosphate","Glucose_media","Lactate_media")},
            final_nmol={g:{"renewed":v[-1],"original":original_arm["protein_nmol"][g][-1]} for g,v in profile["protein_nmol"].items()})
    changes = {}
    for d in (1,6,8,14):
        i = tight["minutes"].index(d*1440)
        paired = {g:t[i]-original["rna_log2"][g][i] for g,t in tight["rna_log2"].items()}
        effect = {}
        for name,run in (("renewed",tight),("original",original)):
            arms = run["arms"]
            effect[name]={g:log2(arms["1"]["protein_nmol"][g][i]/arms["0"]["protein_nmol"][g][i])
                          for g in arms["0"]["protein_nmol"]}
        changes[d] = dict(max_abs_RNA_log2_change=max(map(abs,paired.values())),RNA_log2_difference=paired,
                          protein_treated_control_log2=effect)
    return dict(status="14-day coupled endpoint funded",audit=audit,scores=outcomes,chemistry=chemistry,
                times=changes,source_sha256=source,code_sha256=sha(Path(__file__)))


if __name__=="__main__":
    save(OUT,review())
