"""Reconstruct phase-restricted EGF and inhibitor RNA contrasts in two MCF10A collections."""
import argparse
import gzip
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from scipy import sparse

from review_benary_independent_counts import size_factors
from score_benary_single_cell import LABELS, mapping
from score_flat90_transfer import REG, RESULTS, ROOT, read_json, require, save, sha

MARKERS=RESULTS/"benary_tirosh_phase_markers.tsv"
PUBLISHED=RESULTS/"benary_published_phase_counts.json"
PRIMARY=RESULTS/"benary_single_cell_external_score.json.gz"
PLAN=ROOT/"docs/BENARY_PHASE_BALANCE_PROTOCOL.md"
PHASES=("G1","S","G2M")


def phases_from_scores(scores):
    return np.where(np.max(scores,axis=0)<=0,0,np.argmax(scores,axis=0)+1)


def classify(matrix,labels,markers,excluded):
    allowed=np.asarray([x not in excluded for x in labels])
    totals=np.asarray(matrix[allowed].sum(axis=0)).ravel()
    require(min(totals)>0,"A classified cell lacks eligible transcripts")
    norm=matrix.multiply(10000/totals).tocsr()
    norm.data=np.log1p(norm.data)
    averages=np.asarray(norm.mean(axis=1)).ravel()
    # Assign equal-frequency expression bins with stable ordering for tied genes.
    ordered=np.flatnonzero(allowed)
    bins=np.full(len(labels),-1)
    for number,chunk in enumerate(np.array_split(ordered[np.argsort(averages[ordered],kind="stable")],24)):
        bins[chunk]=number
    modules={p:[labels.get_loc(x) for x in markers[p] if x in labels and x not in excluded] for p in ("S","G2M")}
    all_markers=set(i for ix in modules.values() for i in ix)
    draw=min(len(ix) for ix in modules.values())
    require(draw>=20,"Insufficient eligible phase markers")
    rng=np.random.default_rng(1)
    scores=[]
    for module in modules.values():
        controls=set()
        for i in module:
            pool=np.asarray([j for j in np.flatnonzero(bins==bins[i]) if j not in all_markers])
            controls.update(rng.choice(pool,draw,replace=False).tolist())
        marker_signal=np.asarray(norm[module].mean(axis=0)).ravel()
        control_signal=np.asarray(norm[sorted(controls)].mean(axis=0)).ravel()
        scores.append(marker_signal-control_signal)
    return phases_from_scores(np.asarray(scores)),{k:labels.take(v).tolist() for k,v in modules.items()}


def collect(directory,rep,markers,excluded):
    prefix=f"GSM44228{48+rep}_"
    tags=mapping(directory/(prefix+f"replicate{rep}_sample_annotation.csv.gz"),"sample","name",",")
    assignments=mapping(directory/(prefix+f"replicate{rep}_demultiplex_information.tsv.gz"),"cell_barcode","sample","\t")
    blocks=[]
    labels=[]
    path=directory/(prefix+f"counts_replicate{rep}.tsv.gz")
    with gzip.open(path,"rb") as stream:
        for frame in pd.read_csv(stream,sep="\t",index_col=0,chunksize=256,keep_default_na=False):
            if not blocks:
                conditions=np.asarray([LABELS.index(tags[assignments[b]]) if tags.get(assignments.get(b)) in LABELS else -1
                                       for b in frame.columns])
                keep=conditions>=0
                conditions=conditions[keep]
            blocks.append(sparse.csr_matrix(frame.to_numpy(dtype=np.int32)[:,keep]))
            labels.extend(frame.index.tolist())
    matrix=sparse.vstack(blocks,format="csr")
    index=pd.Index(labels)
    require(index.is_unique,"Ambiguous original gene labels")
    counts={}
    rosters={}
    for name,blocked in (("target_excluded",excluded),("full",set())):
        calls,rosters[name]=classify(matrix,index,markers,blocked)
        counts[name]=np.bincount(3*conditions+calls,minlength=24).reshape(8,3)
        if name=="target_excluded":
            # One sparse cell-to-pseudobulk incidence matrix collects each physical cell exactly once.
            incidence=sparse.csr_matrix((np.ones(len(calls),dtype=np.int32),(np.arange(len(calls)),3*conditions+calls)),
                                        shape=(len(calls),24))
            pseudobulk=(matrix@incidence).toarray().reshape(len(labels),8,3)
    return index,pseudobulk,counts,rosters


def common_phases(control,treated):
    phases=np.flatnonzero(np.minimum(control,treated).min(axis=0)>=10)
    if not len(phases):
        return phases,np.empty(0)
    counts=control[:,phases]
    return phases,(counts/counts.sum(axis=1,keepdims=True)).mean(axis=0)


def direct_standardization(normalized,weights):
    standardized=normalized@weights
    with np.errstate(divide="ignore",invalid="ignore"):
        return np.log2(standardized[:,1]/standardized[:,0])


def values(v):
    return [float(x) if np.isfinite(x) else None for x in v]


def comparison(genome,raw,cell_counts,genes,control,treated):
    available,weights=common_phases(cell_counts[:,control],cell_counts[:,treated])
    require(len(available)>0,"No sufficiently sampled phase in both biological collections")
    genome_pair=np.stack([genome[:,:,i,:][:,:,available] for i in (control,treated)],axis=1)
    target_pair=np.stack([raw[:,:,i,:][:,:,available] for i in (control,treated)],axis=1)
    totals=genome_pair.sum(axis=2)
    factors,n=size_factors(genome_pair.transpose(2,0,1,3).reshape(genome.shape[1],-1))
    factors=factors.reshape(totals.shape)
    median=target_pair/factors[:,:,None,:]
    scaled=target_pair/totals[:,:,None,:]
    # The within-support marginal and the standardized comparison use the same cells.
    merged_reference=genome_pair.sum(axis=3)
    merged_factors,merged_n=size_factors(merged_reference.transpose(2,0,1).reshape(genome.shape[1],4))
    unweighted=target_pair.sum(axis=3)/merged_factors.reshape(2,2,1)
    with np.errstate(divide="ignore",invalid="ignore"):
        marginal=np.log2(unweighted[:,1]/unweighted[:,0])
        within=np.log2(median[:,1]/median[:,0])
    divided=dict(phase_balanced=direct_standardization(median,weights),
                 equal_phase=direct_standardization(median,np.ones(len(weights))/len(weights)),
                 library_total=direct_standardization(scaled,weights),included_marginal=marginal)
    observations={}
    for j,g in enumerate(genes):
        counts=target_pair[:,:,j,:]
        observations[g]=dict(min_umi=int(counts.min()),contrasts={k:values(v[:,j]) for k,v in divided.items()},
            by_phase={PHASES[i]:dict(min_umi=int(counts[:,:,k].min()),counts=counts[:,:,k].tolist(),
                                      log2=values(within[:,j,k])) for k,i in enumerate(available)})
    return dict(conditions=[LABELS[control],LABELS[treated]],common_phases=[PHASES[i] for i in available],
                reference_weights=weights.tolist(),genome_reference_genes=n,merged_reference_genes=merged_n,
                size_factors=factors.tolist(),observations=observations)


def summaries(contrasts,forecasts,panels):
    report={}
    for minimum in (10,1):
        for name in ("phase_balanced","equal_phase","library_total","included_marginal"):
            grouped={}
            for label,genes in panels.items():
                subset=[g for g in genes if all(g in t["observations"] and t["observations"][g]["min_umi"]>=minimum for t in contrasts)]
                scores={}
                for repeat in ("mean","rep1","rep2"):
                    errors={}
                    for g in subset:
                        pairs=[v["observations"][g]["contrasts"][name] for v in contrasts]
                        obs=np.asarray([mean(x) if repeat=="mean" else x[int(repeat[-1])-1] for x in pairs])
                        errors[g]={"native":float(np.abs(np.asarray(forecasts[g])-obs).mean()),
                                   "constant":float(np.abs(obs).mean()),"observed_log2":obs.tolist()}
                    scores[repeat]=dict(n=len(errors),native_mae=mean(v["native"] for v in errors.values()) if errors else None,
                        constant_mae=mean(v["constant"] for v in errors.values()) if errors else None,
                        wins=sum(v["native"]<v["constant"] for v in errors.values()),genes=errors)
                grouped[label]=scores
            report.setdefault(str(minimum),{})[name]=grouped
    return report


def run(directory):
    source=read_json(PRIMARY)
    figure=read_json(PUBLISHED)
    require(sha(MARKERS)==figure["markers_sha256"] and list(LABELS)==figure["sample_conditions"],"Marker source or tag order differs")
    published=np.asarray(figure["published_phase_counts"])
    require(np.array_equal(published.sum(axis=2),[r["singlets"] for r in source["collections"]]),"S7C totals differ from GEO cells")
    table=pd.read_csv(MARKERS,sep="\t")
    markers={p:table.loc[table.phase==p,"gene"].tolist() for p in PHASES[1:]}
    target_ids=read_json(RESULTS/"flat90_gupta_stock_freeze.json")
    registered=read_json(REG)["genes"]
    excluded={"MYC"}|{a for g in target_ids["target_ids"] for a in registered[g]["accepted_symbols"]}
    for rep,r in enumerate(source["collections"],1):
        require(all(sha(directory/p)==digest for p,digest in r["source_sha256"].items()),"Source collection changed")
    cohorts=[collect(directory,r,markers,excluded) for r in (1,2)]
    shared=cohorts[0][0].intersection(cohorts[1][0])
    genome=np.stack([v[1][v[0].get_indexer(shared)] for v in cohorts])
    genes=sorted(source["counts"])
    raw=np.stack([v[1][v[0].get_indexer([source["target_labels"][r][g] for g in genes])] for r,v in enumerate(cohorts)])
    require(all(np.array_equal(raw[:,j].sum(axis=2),source["counts"][g]) for j,g in enumerate(genes)),"RNA totals failed replay")
    cell_counts=np.asarray([r[2]["target_excluded"] for r in cohorts])
    fractions={}
    for mode in ("full","target_excluded"):
        classified=np.asarray([r[2][mode] for r in cohorts])
        err=(classified-published)/published.sum(axis=2,keepdims=True)
        fractions[mode]=dict(counts=classified.tolist(),mean_abs_fraction_error=float(np.abs(err).mean()),
                             max_abs_fraction_error=float(np.abs(err).max()))
    panels=dict(broad=target_ids["target_ids"],persistent=target_ids["repeat_misses"],
                four_previous_EGF_winners=["BAD","CFLAR","FOXO3","PLCG2"],MYC=["MYC"])
    regimes={}
    for name,treated,control in (("EGF",[1,2,5],[0,0,0]),("MEK",[4,7],[2,5]),("PI3K",[3,6],[2,5])):
        clocks=[comparison(genome,raw,cell_counts,genes,c,t) for c,t in zip(control,treated)]
        arm="native_"+("EGF_1.0" if name=="EGF" else name+"_0.1")
        regimes[name]=dict(clocks=clocks,panels=summaries(clocks,source["forecasts"][name][arm],panels))
    return dict(plan_sha256=sha(PLAN),scores_sha256=sha(PRIMARY),figure_sha256=sha(PUBLISHED),markers_sha256=sha(MARKERS),
        published_counts=published.tolist(),assignments=fractions,detected_markers=[v[3] for v in cohorts],
        excluded_phase_symbols=sorted(excluded),regimes=regimes)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    save(RESULTS/"benary_target_excluded_phase_balance.json.gz",run(cli.parse_args().directory))
