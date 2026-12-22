"""Test untreated RIKEN phase profiles in two independently collected Benary EGF time courses."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from freeze_riken_boston_phase import FROZEN,MARKERS
from score_benary_phase_balance import collect
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_riken_boston_phase import SEAL


def predicted_shift(profile,control,treated):
    weights=np.asarray([control,treated])
    require(weights.shape==(2,3) and weights.min()>=0 and weights.sum(axis=1).min()>0 and min(profile)>0,
            "Missing support for the phase prediction")
    return float(np.log2(np.average(profile,weights=weights[1])/np.average(profile,weights=weights[0])))


def study(directory,plan):
    input_path=RESULTS/"benary_single_cell_external_score.json.gz"
    require(sha(FROZEN)==SEAL and sha(plan)=="77adc670fd99ccdcea8d523b3de2f981d1c89186f9303a1213615abc69fcb40c","Changed frozen phase hypothesis")
    fit,source=read_json(FROZEN),read_json(input_path)
    for c in source["collections"]:
        for name,digest in c["source_sha256"].items():
            require(sha(directory/name)==digest,"Changed Benary raw input")
    require(sha(directory/"GSE147259_RAW.tar")==source["raw_tar_sha256"],"Changed source archive")
    markers=pd.read_csv(MARKERS,sep="\t").groupby("phase").gene.agg(list).to_dict()
    excluded=set(fit["excluded"])
    native=source["forecasts"]["EGF"]["native_EGF_1.0"]
    records={method:{} for method in ("background","all_UMI","median_ratio")}
    time_columns=[source["conditions"].index(t) for t in ("15h","20h","30h")]
    estimates={};weights=[]
    for rep in (0,1):
        labels,counts,cells,rosters=collect(directory,rep+1,markers,excluded)
        background=counts[[g not in excluded for g in labels]].sum(axis=0)
        total=counts.sum(axis=0)
        require(total.sum(axis=1).tolist()==source["total_umi"][rep],"Original collection UMI failed replay")
        require(not excluded.intersection(sum(rosters["target_excluded"].values(),[])),"Outcome in classifier")
        weights.append(dict(background=background.tolist(),total=total.tolist(),cells=cells["target_excluded"].tolist()))
        for g,target in fit["donors"].items():
            if g not in native or g not in source["target_labels"][rep]:
                continue
            sym=source["target_labels"][rep][g]
            if sym is None or sym not in labels:
                continue
            require(sym in fit["aliases"][g],"Unregistered target identity")
            raw=counts[labels.get_loc(sym)].sum(axis=1)
            require(raw.tolist()==source["counts"][g][rep],"Original target UMIs failed replay")
            for tick,j in enumerate(time_columns):
                for method,phase_mass,field in (("background",background,"per_background_UMI"),
                        ("all_UMI",total,"per_all_UMI"),("median_ratio",background,"per_background_UMI")):
                    if min(raw[0],raw[j])<10:
                        continue
                    if method=="median_ratio":
                        y=source["observations"]["EGF"]["median_ratio"][g][tick]["replicates"][rep]
                    else:
                        mass=phase_mass.sum(axis=1)
                        y=float(np.log2((raw[j]/mass[j])/(raw[0]/mass[0])))
                        if method=="all_UMI":
                            old=source["observations"]["EGF"]["library_total"][g][tick]["replicates"][rep]
                            require(abs(y-old)<1e-12,"Original Benary fold failed replay")
                    shift=predicted_shift(target[field],phase_mass[0],phase_mass[j]) if target["eligible"] else 0.
                    estimates[method,g,tick,rep]=(y,shift)
    for method in records:
        methods={}
        for panel,group in (("broad",set(fit["donors"])),("remainder",set(fit["remainder"]))):
            eligible=sorted(g for g in group if all((method,g,t,r) in estimates for t in range(3) for r in (0,1)))
            for restricted in (False,True):
                genes=[g for g in eligible if not restricted or fit["donors"][g]["eligible"]]
                by_repeat={}
                for name,reps in (("mean",[0,1]),("collection_1",[0]),("collection_2",[1])):
                    clock_errors={k:[] for k in ("constant","composition","native","native_plus_composition")}
                    measured={}
                    for g in genes:
                        measured[g]=[]
                        for tick in range(3):
                            y=mean(estimates[method,g,tick,rep][0] for rep in reps)
                            shift=mean(estimates[method,g,tick,rep][1] for rep in reps)
                            pred=dict(constant=0.,composition=shift,native=native[g][tick],native_plus_composition=native[g][tick]+shift)
                            measured[g].append(dict(observed=y,predicted=pred))
                            for k,p in pred.items():
                                clock_errors[k].append(abs(y-p))
                    for g,points in measured.items():
                        by_gene={k:mean(abs(p["observed"])-abs(p["observed"]-p["predicted"][k]) for p in points) for k in clock_errors}
                        for p in points:
                            p["mean_gene_gains"]=by_gene
                    by_repeat[name]=dict(n=len(genes),MAE={k:mean(e) for k,e in clock_errors.items()},
                        wins={k:[g for g,v in measured.items() if v[0]["mean_gene_gains"][k]>.05] for k in clock_errors})
                    if name=="mean" and not restricted:
                        records[method].update(measured)
                methods[panel+("_common_supported" if restricted else "_measurable")]=by_repeat
        records[method]={"panels":methods,"genes":records[method]}
    return dict(analyses=records,weights=weights,source_sha256=sha(input_path),raw_sha256=source["raw_tar_sha256"],
                donor_sha256=SEAL,plan_sha256=sha(plan),code_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("plan",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    save(args.output,study(args.directory,args.plan))
    print(sha(args.output))
