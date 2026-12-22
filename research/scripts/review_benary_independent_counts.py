"""Reconstruct Benary pseudobulk RNA and primary model error from the original deposited archive."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha

CONDITIONS=["0h","15h","20h","20h/PI3Ki(15h)","20h/MEKi(15h)","30h","30h/PI3Ki(15h)","30h/MEKi(15h)"]
PRIMARY=RESULTS/"benary_single_cell_external_score.json.gz"
SEAL=RESULTS/"benary_single_cell_forecast_seal.json"


def pseudobulk(archive,rep):
    prefix=f"GSM44228{48+rep}_"
    filenames=[f"replicate{rep}_sample_annotation.csv.gz",f"replicate{rep}_demultiplex_information.tsv.gz",f"counts_replicate{rep}.tsv.gz"]
    members={n:archive.extractfile(prefix+n).read() for n in filenames}
    frames=[pd.read_csv(BytesIO(members[n]),compression="gzip",sep=sep,dtype=str,index_col=0)
            for n,sep in zip(filenames[:2],[",","\t"])]
    tags,barcodes=(f.iloc[:,0] for f in frames)
    require(tags.index.is_unique and barcodes.index.is_unique,"Duplicate physical tag or barcode")
    stream=gzip.GzipFile(fileobj=BytesIO(members[filenames[2]]))
    matrices=[]
    for part in pd.read_csv(stream,sep="\t",index_col=0,chunksize=256,keep_default_na=False):
        if not matrices:
            columns=part.columns
            require(columns.is_unique,"Repeated cell column")
            mapped=barcodes.reindex(columns).map(tags)
            positions=[np.flatnonzero(mapped==condition) for condition in CONDITIONS]
            require(all(len(ix)>0 for ix in positions),"Empty experimental tag")
        require(part.columns.equals(columns),"Changed physical cells within library")
        counts=part.to_numpy(dtype=np.int64)
        require((counts>=0).all(),"Negative transcript UMI")
        totals=np.column_stack([counts[:,ix].sum(axis=1) for ix in positions])
        matrices.append(pd.DataFrame(totals,index=part.index,columns=CONDITIONS))
    genes=pd.concat(matrices)
    require(genes.index.is_unique,"Repeated gene label")
    return genes,dict(matrix_cells=len(columns),annotated_barcodes=len(barcodes),
        per_condition={k:len(v) for k,v in zip(CONDITIONS,positions)},
        source_sha256={prefix+n:sha256(v).hexdigest() for n,v in members.items()})


def size_factors(matrix):
    positive=matrix[(matrix>0).all(axis=1)]
    require(len(positive)>0,"No complete transcripts for genome-wide normalization")
    logged=np.log(positive)
    return np.exp(np.median(logged-logged.mean(axis=1)[:,None],axis=0)),len(positive)


def contrast_curves(raw,factors,treated,control):
    needed=sorted(set(treated+control))
    allowed=(raw[:,:,needed]>=10).all(axis=(0,2))
    normalized=raw/factors[:,None,:]
    with np.errstate(divide="ignore",invalid="ignore"):
        changes=np.log2(normalized[:,:,treated]/normalized[:,:,control])
    changes[:,~allowed,:]=np.nan
    return allowed,changes


def check(archive_path):
    seal=read_json(SEAL)
    targets=read_json(RESULTS/"flat90_gupta_stock_freeze.json")
    registered=read_json(REG)["genes"]
    labels={g:registered[g]["accepted_symbols"] for g in targets["target_ids"]}
    labels["MYC"]=["MYC"]
    with tarfile.open(archive_path) as archive:
        cohorts=[pseudobulk(archive,r) for r in (1,2)]
    tables,physical=zip(*cohorts)
    shared=tables[0].index.intersection(tables[1].index)
    factors,n=size_factors(np.column_stack([t.loc[shared].to_numpy() for t in tables]))
    factors=factors.reshape(2,8)
    identities={g:[list(t.index.intersection(synonyms)) for t in tables] for g,synonyms in labels.items()}
    genes=[g for g,names in identities.items() if all(len(v)==1 for v in names)]
    raw=np.stack([t.loc[[identities[g][i][0] for g in genes]].to_numpy() for i,t in enumerate(tables)])
    canonical=read_json(PRIMARY)
    require(sha(archive_path)==canonical["raw_tar_sha256"] and sha(SEAL)==canonical["forecast_seal_sha256"],
            "Divergent experiment or forecast seal")
    for i,r in enumerate(physical):
        expected=canonical["collections"][i]
        require(list(r["per_condition"].values())==expected["singlets"] and
                all(r[k]==expected[k] for k in ("matrix_cells","annotated_barcodes","source_sha256")),
                "Physical counts or source files differ")
    require(n==canonical["reference_genes"] and np.allclose(factors,canonical["size_factors"],rtol=2e-14,atol=0),
            "Genome-wide size-factor mismatch")
    require(all(np.array_equal(raw[:,j,:],canonical["counts"][g]) for j,g in enumerate(genes))
            and set(canonical["counts"])==set(genes),"Independent raw totals differ")
    report={}
    discrepancy=0.
    for regime,tx,ctl in [("EGF",[1,2,5],[0,0,0]),("MEK",[4,7],[2,5]),("PI3K",[3,6],[2,5])]:
        eligible,curves=contrast_curves(raw,factors,tx,ctl)
        hours=[15,20,30] if regime=="EGF" else [20,30]
        time_index=[(15,20,30).index(h) for h in hours]
        arms={"constant":np.zeros((len(genes),len(hours)))}
        for variant,metadata in seal["models"].items():
            name=f"benary_single_cell_{variant}_tight.json.gz"
            require(sha(RESULTS/name)==metadata["files"][name],"Forecast array changed")
            model=read_json(RESULTS/name)
            for arm,states in model["arms_nM"].items():
                if arm.split("_")[0]!=regime:
                    continue
                denominators=([model["prior_nM"][g][0]]*len(hours) if regime=="EGF" else
                        [model["arms_nM"]["EGF_1.0"][g][i] for i in time_index] for g in genes)
                arms[variant+"_"+arm]=np.log2(np.asarray([[states[g][i] for i in time_index] for g in genes])/list(denominators))
        report[regime]={}
        for label,roster in (("broad",targets["target_ids"]),("persistent",targets["repeat_misses"]),("MYC",["MYC"]),("CCNE2",["CCNE2"])):
            mask=eligible & np.isin(genes,list(roster))
            report[regime][label]={}
            for sample,values in (("mean",curves.mean(axis=0)),("rep1",curves[0]),("rep2",curves[1])):
                reference=canonical["summaries"][regime]["median_ratio"][label][sample]
                require(set(reference)==set(arms),"Forecast scenarios changed")
                group={}
                for arm,predicted in arms.items():
                    losses=np.abs(predicted[mask]-values[mask]).mean(axis=1)
                    wins=int((losses<np.abs(values[mask]).mean(axis=1)).sum())
                    want=reference[arm]
                    require(len(losses)==want["n"] and wins==want["wins"],"Target eligibility or win count differs")
                    mae=float(losses.mean()) if len(losses) else None
                    if mae is not None:
                        errors=np.asarray([want["gene_mae"][g] for g in np.asarray(genes)[mask]])
                        discrepancy=max(discrepancy,abs(mae-want["mae"]),float(np.max(abs(losses-errors))))
                    group[arm]=dict(n=len(losses),wins=wins,mae=mae)
                report[regime][label][sample]=group
    require(discrepancy<2e-12,"Independent normalized scores disagree")
    return dict(archive_sha256=sha(archive_path),scores_sha256=sha(PRIMARY),seal_sha256=sha(SEAL),collections=physical,
        shared_gene_labels=len(shared),normalization_genes=n,size_factors=factors.tolist(),
        unresolved=sorted(set(labels)-set(genes)),max_absolute_per_gene_or_panel_mae_difference=discrepancy,panels=report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    save(RESULTS/"benary_independent_counts_review.json.gz",check(cli.parse_args().archive))
