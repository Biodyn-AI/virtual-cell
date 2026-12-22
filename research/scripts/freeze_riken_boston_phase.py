"""Freeze phase-dependent RNA fractions in untreated RIKEN cells and Boston-free forecasts."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from challenge_riken_tgfb_doses import PREFIX,SOURCE_HASHES,tag_columns
from forecast_tgfb_lab_consensus import FIT,consensus_gain,rna_fold
from score_benary_phase_balance import MARKERS,PHASES,classify
from score_flat90_transfer import REG,RESULTS,read_json,require,save,sha

PLAN=RESULTS.parent/"docs/RNA_RIKEN_BOSTON_PHASE_PLAN.md"
FROZEN=RESULTS/"rna_riken_boston_phase_forecast.json.gz"
DAYS=(0,4,5,6)


def phase_sums(counts,calls,background_rows):
    require(counts.shape==(len(background_rows),len(calls)) and set(calls)=={0,1,2},"Incomplete phase population")
    flags=sparse.csr_matrix((np.ones(len(calls),dtype=np.int64),(np.arange(len(calls)),calls)),shape=(len(calls),3))
    by_phase=(counts@flags).toarray()
    return by_phase,by_phase[np.asarray(background_rows)].sum(axis=0),by_phase.sum(axis=0),np.bincount(calls,minlength=3)


def marker_calls(counts,labels,excluded):
    labels=pd.Index(labels)
    markers=pd.read_csv(MARKERS,sep="\t").groupby("phase").gene.agg(list).to_dict()
    unique=~labels.duplicated(keep=False)
    calls,roster=classify(counts[unique],labels[unique],markers,excluded)
    require(not excluded.intersection(roster["S"]+roster["G2M"]),"Target in phase markers")
    return calls,roster


def freeze(directory):
    for name,digest in SOURCE_HASHES.items():
        require(sha(directory/(PREFIX+name))==digest,"Changed RIKEN source")
    registration=read_json(REG)["genes"]
    calibration=read_json(FIT)
    native_path=RESULTS/"tgfb_six_day_native_forecasts.json.gz"
    require(sha(FIT)=="721cd7893bd426c6f5cb6304842211e426f1c706c67c67e2ee9fd82beee9a5e2" and
            sha(native_path)=="926e0055d3b9a9fbd1fd63c5ecacbecee98f638b89a9ed00e1bc5b29e108c18a","Changed original RNA model")
    native=read_json(native_path)
    targets=sorted(calibration["gains"])
    aliases={g:registration[g]["accepted_symbols"] for g in targets}
    excluded={"MYC","C-MYC","c-Myc"}|set().union(*aliases.values())|set(targets)
    with gzip.open(directory/(PREFIX+"barcodes.tsv.gz"),"rt") as f:
        barcodes=[line.strip() for line in f]
    with gzip.open(directory/(PREFIX+"Concentration_GBC_annotation_Samples.csv.gz"),"rt") as f:
        untreated=tag_columns(barcodes,csv.DictReader(f))[0]
    with gzip.open(directory/(PREFIX+"genes.tsv.gz"),"rt") as f:
        features=list(csv.reader(f,delimiter="\t"))
    with gzip.open(directory/(PREFIX+"matrix.mtx.gz"),"rb") as f:
        # Only untreated columns enter phase labels, expression bins and concentrations.
        counts=mmread(f).tocsc()[:,untreated].astype(np.int32).tocsr()
    require(len(untreated)==1337 and counts.shape==(len(features),len(untreated)),"Changed untreated RIKEN cohort")
    symbols=[g for _,g in features]
    identity={gene:i for i,(ens,gene) in enumerate(features) if gene in targets and registration[gene]["id"]==ens}
    require(len(identity)==len(targets)==89,"Unmatched stable target")
    calls,roster=marker_calls(counts,symbols,excluded)
    per_phase,background,total,cells=phase_sums(counts,calls,[s not in excluded for s in symbols])
    require(min(background)>0 and min(cells)>=10,"Insufficient donor depth")
    gains={g:consensus_gain({lab:[value] for lab,value in estimates.items() if lab!="Boston"})
           for g,estimates in calibration["per_lab_log_multiplier"].items()}
    donors={g:{"UMI":per_phase[i].tolist(),"eligible":bool(min(per_phase[i])>=10),
               "per_background_UMI":(per_phase[i]/background).tolist(),"per_all_UMI":(per_phase[i]/total).tolist()}
            for g,i in identity.items()}
    forecasts={day:{g:dict(native=native["models"]["native_weighted"][g][native["minutes"].index(day*1440)],
                            eight_donors=rna_fold(gains[g],day*1440,calibration["half_minutes"][g]))
                    for g in targets} for day in DAYS[1:]}
    return dict(phases=PHASES,untreated_cells=cells.tolist(),background_UMI=background.tolist(),all_UMI=total.tolist(),
                donors=donors,forecast=forecasts,aliases=aliases,excluded=sorted(excluded),markers=roster,
                remainder=calibration["remainder"],source_sha256=SOURCE_HASHES,plan_sha256=sha(PLAN),
                code_sha256=sha(Path(__file__)),frozen_sources={p.name:sha(p) for p in (FIT,native_path,REG,MARKERS)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("--output",type=Path,default=FROZEN)
    args=cli.parse_args()
    save(args.output,freeze(args.source))
    print(sha(args.output))
