"""Count independent RNA study votes, leave-culture effects, and progress on the registered remainder."""
import argparse
from statistics import mean

from forecast_tgfb_lab_consensus import FIT
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_lab_consensus import SEAL


def vote(gains):
    return mean(gains) > .05


def review():
    result = RESULTS/"tgfb_lab_consensus_independent.json.gz"
    nine = RESULTS/"rna_replication_nine_studies.json.gz"
    experiment, fit = read_json(result), read_json(FIT)
    require(experiment["forecast_sha256"]==SEAL and sha(nine)==fit["source_sha256"][nine.name], "Enrollment changed")
    fl=experiment["studies"]["Florida"]["6"]["records"]
    mgh=experiment["studies"]["MGH"]
    previous=read_json(nine)["per_gene_study_gains"]
    donors_left_out={}
    for lab,records in fit["retrospective_omitted_lab_gains"].items():
        donors_left_out[lab]={p:mean(records[g] for g in set(genes)&records.keys())
                              for p,genes in (("all",fit["gains"]),("remainder",fit["remainder"]))}
    all_genes=set(fit["gains"])
    earlier={g:sum(v>.05 for v in previous[g].values()) for g in all_genes}
    require({g for g,v in earlier.items() if v<2}==set(fit["remainder"]), "Historic cohort changed")
    shared=sorted(fl.keys() & mgh["3"]["records"].keys() & mgh["6"]["records"].keys())
    output={}
    for profile in ("native_weighted","reduced_consensus","native_consensus","reduced_omit_MGH"):
        fl_wins=sorted(g for g,row in fl.items() if vote([row["gain"][profile]]))
        fl_stable=sorted(g for g in fl_wins if all(abs(o)-abs(o-fl[g]["prediction"][profile])>.05 for o in fl[g]["omit"]))
        mgh_wins=sorted(g for g in shared if vote([mgh[day]["records"][g]["gain"][profile] for day in ("3","6")]))
        reproduced=sorted(set(fl_wins)&set(mgh_wins))
        stable_both=sorted(g for g in set(fl_stable)&set(reproduced)
                           if all(mgh[day]["records"][g]["gain"][profile]>.05 for day in ("3","6")))
        added=sorted(g for g in fl_wins if earlier[g]==1)
        omission_mae={}
        for name,panel in (("all",all_genes),("remainder",fit["remainder"]),("historical",fit["historical"])):
            enrolled=sorted(set(panel)&fl.keys())
            omission_mae[name]={}
            for model in ("constant",profile):
                errors=[mean(abs(fl[g]["omit"][i]-fl[g]["prediction"][model]) for g in enrolled) for i in range(9)]
                omission_mae[name][model]=errors
        output[profile]=dict(Florida_wins=fl_wins,Florida_stable=fl_stable,MGH_wins=mgh_wins,both=reproduced,
                             stable_both=stable_both,new_replicated_with_Florida=added,
                             total_replicated_with_Florida=sum(v>=2 for v in earlier.values())+len(added),
                             Florida_omission_mae=omission_mae)
    return dict(profiles=output,shared=shared,nine_donor_cross_validation=donors_left_out,
                fit_sha256=sha(FIT),nine_study_sha256=sha(nine),evaluation_sha256=sha(result))


def independent_replication():
    florida_path=RESULTS/"tgfb_lab_consensus_independent.json.gz"
    grenoble_path=RESULTS/"tgfb_grenoble_array_transfer.json.gz"
    older=RESULTS/"rna_replication_nine_studies.json.gz"
    florida=read_json(florida_path)["studies"]["Florida"]["6"]["records"]
    grenoble=read_json(grenoble_path)["primary"]["records"]
    previous=read_json(older)["per_gene_study_gains"]
    remainder=set(read_json(FIT)["remainder"])
    profiles={}
    for model in ("native_weighted","native_consensus","reduced_consensus"):
        wins_fl={g for g,v in florida.items() if v["gain"][model]>.05}
        wins_gr={g for g,v in grenoble.items() if v["gain"][model]>.05}
        replicated=wins_fl&wins_gr
        stable={g for g in replicated if all(abs(o)-abs(o-florida[g]["prediction"][model])>.05 for o in florida[g]["omit"])
                and all(abs(o)-abs(o-grenoble[g]["prediction"][model])>.05 for o in grenoble[g]["passage_log2"])}
        updated={g for g,v in previous.items() if sum(x>.05 for x in v.values())+(g in wins_fl)+(g in wins_gr)>=2}
        profiles[model]=dict(Florida=sorted(wins_fl),Grenoble=sorted(wins_gr),both=sorted(replicated),both_stable=sorted(stable),
                             remainder_both=sorted(replicated&remainder),remainder_stable=sorted(stable&remainder),
                             eleven_study_count=len(updated),eleven_study_additions=sorted(updated&remainder))
    return dict(common_genes=sorted(florida.keys()&grenoble.keys()),profiles=profiles,
                receipts={p.name:sha(p) for p in (florida_path,grenoble_path,older,FIT)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grenoble",action="store_true")
    if cli.parse_args().grenoble:
        save(RESULTS/"tgfb_lab_consensus_two_independent.json.gz",independent_replication())
    else:
        save(RESULTS/"tgfb_lab_consensus_replication.json.gz",review())
