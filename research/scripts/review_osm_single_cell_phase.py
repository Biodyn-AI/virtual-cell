"""Reconstruct published sample calls and phase-balanced OSM/EGF RNA contrasts in GSE307221."""
import argparse
import csv
import gzip
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from forecast_osm_egf_convergence import COMBINED
from forecast_osm_stat3_rna import FORECAST
from score_benary_phase_balance import MARKERS,PHASES,classify
from score_egf_convergence import SEAL,contrasts,panel_score
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_osm_rna_transfer import INPUT_HASHES,SINGLE,assign_tags

AUTHOR_SHA={"scRNAseq_shHIF1A_Figure4.Rmd":"3944d8b04a67747d9c5852f020e353a500b7494b711a6dd7108c4e45115d5117",
            "source-demux.R":"7f7e2c8ab7da5ec8d11a94f41eed5fbe635fd40776e6fc4ccbe09ca03b73ae11"}


def load_matrix(directory):
    hashes={k:v for k,v in INPUT_HASHES.items() if k!="mclean-counts.csv.gz"} | AUTHOR_SHA
    require(all(sha(directory/name)==digest for name,digest in hashes.items()),"Changed raw cell or classification file")
    with gzip.open(directory/(SINGLE+"features.tsv.gz"),"rt") as stream:
        features=pd.read_csv(stream,sep="\t",header=None,names=["id","symbol","kind"],dtype=str)
    with gzip.open(directory/(SINGLE+"barcodes.tsv.gz"),"rt") as stream:
        cells=stream.read().splitlines()
    with gzip.open(directory/(SINGLE+"matrix.mtx.gz"),"rb") as stream:
        matrix=mmread(stream).tocsr().astype("int32")
    require(matrix.shape==(len(features),len(cells)) and len(set(cells))==len(cells) and matrix.data.min()>0,"Invalid count matrix")
    with gzip.open(directory/"adt.csv.gz","rt") as stream:
        mapping={"A"+re.fullmatch(r"TotalSeq-A-(\d+)_\d+",r["name"])[1]:r["condition"] for r in csv.DictReader(stream)}
    antibodies=features.kind=="Antibody Capture"
    tag_ids=features[antibodies].id.tolist()
    require(len(mapping)==len(set(tag_ids))==6 and set(mapping)==set(tag_ids),"Antibody metadata mismatch")
    tags=pd.DataFrame(matrix[np.flatnonzero(antibodies)].toarray().T,index=cells,columns=tag_ids)
    rna=features.kind=="Gene Expression"
    require((rna|antibodies).all(),"Unknown feature class")
    return matrix[np.flatnonzero(rna)],features[rna].reset_index(drop=True),tags,mapping,hashes


def quality_mask(features,totals,mt):
    return (features>2000)&(features<7500)&(100*mt.astype(float)<8*totals.astype(float))


def standardized(counts,totals,weights):
    """Use the same phase-conditional RNA library units in both arms."""
    stocks=(counts/totals)@weights
    return np.log2(stocks[:,1]/stocks[:,0])


def run(directory,workspace,operation):
    matrix,features,tags,mapping,hashes=load_matrix(directory)
    if operation=="tags":
        tags.to_csv(workspace/"osm_tag_counts.tsv.gz",sep="\t",index_label="barcode")
        return
    labels_file=workspace/"osm_author_tags.tsv"
    labels=pd.read_csv(labels_file,sep="\t",index_col="barcode").tag
    require(labels.index.equals(tags.index) and set(labels)==set(mapping)|{"Negative","Doublet"},"Unknown barcode or tag call")
    native0=read_json(FORECAST)
    require(sha(COMBINED)==SEAL,"Changed OSM/EGF predictions")
    donor=read_json(COMBINED)
    curves=contrasts(donor)
    models={k:{} for k in ("initial","native_EGF_only","shared")}
    for g,r in curves.items():
        native=native0["genes"][g]["native_EGF_log2"]
        models["initial"][g]=[r["additive_OSM"]-native]
        models["native_EGF_only"][g]=[-native]
        models["shared"][g]=[r["OSM_vs_EGF"]]
    original=assign_tags(tags.to_numpy().T,3)
    original_labels=np.array([tags.columns[i] if i>=0 else "no_call" for i in original])
    cross=pd.crosstab(labels,original_labels)
    totals=np.asarray(matrix.sum(axis=0)).ravel()
    mt=np.asarray(matrix[np.flatnonzero(features.symbol.str.startswith("MT-"))].sum(axis=0)).ravel()
    qc=quality_mask(matrix.getnnz(axis=0),totals,mt)
    keep=qc & labels.isin(mapping).to_numpy()
    assigned=np.array([mapping[k] for k in labels[keep]])
    matrix=matrix[:,keep].tocsr()
    # Deduplicate ambiguous symbols for phase scoring, retaining all endogenous features in CPM totals.
    unique=~features.symbol.duplicated(keep=False)
    markers=pd.read_csv(MARKERS,sep="\t").groupby("phase").gene.agg(list).to_dict()
    phase,rosters=classify(matrix[np.flatnonzero(unique)],pd.Index(features[unique].symbol),markers,set(donor["genes"]))
    groups=list(mapping.values())
    cols=np.array([3*groups.index(name)+p for name,p in zip(assigned,phase,strict=True)])
    incidence=sparse.csr_matrix((np.ones(len(cols),dtype=np.int32),(np.arange(len(cols)),cols)),shape=(len(cols),18))
    pseudo=(matrix@incidence).toarray().reshape(len(features),6,3)
    cell_n=np.bincount(cols,minlength=18).reshape(6,3)
    gene_ix={}
    for g,row in native0["genes"].items():
        ix=features.index[features.id==row["id"]].tolist()
        if ix:
            require(len(ix)==1 and features.loc[ix[0],"symbol"]==g,"Unresolved native cell gene")
            gene_ix[g]=ix[0]
    ordered=list(gene_ix)
    ids=list(gene_ix.values())
    reports={}
    for context in ("shSCR","shHIF1A"):
        arms=[groups.index(context+"_"+arm) for arm in ("EGF","OSM")]
        summed=pseudo[:,arms,:].sum(axis=2)
        total=summed.sum(axis=0)
        def score(fold,eligible):
            obs={g:[float(fold[j])] for j,g in enumerate(ordered) if eligible[j]}
            return panel_score(obs,models,donor["historical"])
        def marginal(table):
            lib=table.sum(axis=0)
            scaled=table[ids]*np.mean(lib)/lib
            return np.log2((scaled[:,1]+.5)/(scaled[:,0]+.5))
        all_genes=score(marginal(summed),summed[ids].min(axis=1)>=10)
        phases=np.flatnonzero(cell_n[arms].min(axis=0)>=10)
        require(len(phases)>0,"No populated common phases")
        strata=pseudo[:,arms,:][:,:,phases]
        genome_totals=strata.sum(axis=0)
        weights=cell_n[arms[0],phases]/cell_n[arms[0],phases].sum()
        eligible=strata[ids].min(axis=(1,2))>=10
        # Score only cells and targets that support both the marginal and standardized estimate.
        selected={g:j for j,g in enumerate(ordered) if eligible[j]}
        folds=standardized(strata[np.array(ids)[eligible]],genome_totals,weights)
        conditional=panel_score({g:[float(v)] for g,v in zip(selected,folds,strict=True)},models,donor["historical"])
        reports[context]=dict(all=all_genes,standardized=conditional,matched_marginal=score(marginal(strata.sum(axis=2)),eligible),
            supported_phases=[PHASES[i] for i in phases],weights=weights.tolist(),rna_umi=total.tolist())
    report=dict(source_sha256=hashes,marker_sha256=sha(MARKERS),label_file_sha256=sha(labels_file),forecast_sha256=SEAL,
        actual_calls=labels.value_counts().to_dict(),ratio3_vs_author={str(k):{str(a):int(b) for a,b in v.items()} for k,v in cross.to_dict().items()},
        rna_qc_cells=int(qc.sum()),singlets_after_qc=int(keep.sum()),rna_qc_by_call=labels[qc].value_counts().to_dict(),
        phase_markers=rosters,cells_by_phase={g:dict(zip(PHASES,n.tolist())) for g,n in zip(groups,cell_n,strict=True)},reports=reports)
    save(RESULTS/"osm_single_cell_author_phase.json.gz",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("workspace",type=Path)
    cli.add_argument("operation",choices=("tags","score"))
    args=cli.parse_args()
    run(args.directory,args.workspace,args.operation)
