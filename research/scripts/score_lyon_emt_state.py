"""Score five held Lyon single-cell libraries against frozen autonomous and marker-conditioned models."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from scipy.sparse import csc_matrix

from forecast_lyon_emt_state import OUT, NATIVE, emt_coordinate
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_six_day_single_cell import pairwise_log
from score_tgfb_smad_rna import normalize_counts
from score_tgfb_transcription_occupancy import summarize_panel


def sparse_totals(features,cells,indices,values,pointers):
    require(pointers.shape == (cells+1,) and pointers[0]==0 and pointers[-1]==len(values) and len(indices)==len(values)
            and (np.diff(pointers)>=0).all() and (values>0).all() and np.issubdtype(values.dtype,np.integer)
            and indices.min()>=0 and indices.max()<features, "Invalid CSC counts or physical cell boundaries")
    matrix = csc_matrix((values,indices,pointers),shape=(features,cells))
    matrix.sort_indices()
    require(matrix.has_canonical_format,"Repeated physical cell/gene count")
    return np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64), matrix.getnnz(axis=1)


def library(path):
    import h5py
    with h5py.File(path) as h5:
        matrix = h5["matrix"]
        n,c = map(int,matrix["shape"][:])
        names = tuple(matrix["features"]["id"].asstr()[:])
        types = matrix["features"]["feature_type"].asstr()[:]
        barcodes = matrix["barcodes"].asstr()[:]
        require(len(names)==n==len(set(names)) and len(barcodes)==c==len(set(barcodes)) and
                "Gene Expression" in types and set(types) <= {"Gene Expression","Multiplexing Capture"}, "Ambiguous 10x assay, features or barcodes")
        counts,detected = sparse_totals(n,c,matrix["indices"][:],matrix["data"][:],matrix["indptr"][:])
    # The deposited matrices include twelve sample-tag features in addition
    # to RNA. Only gene-expression UMIs belong in the expression denominator.
    expression = types == "Gene Expression"
    return tuple(n for n,keep in zip(names,expression) if keep),counts[expression],detected[expression],c


def score(directory):
    require(sha(OUT) == "c79a5e6f74b9510018170e118715c64ed5d767c42ab73b2b838a9b0991804a02","Changed EMT program")
    frozen = read_json(OUT)
    require(sha(NATIVE) == frozen["native_sha256"],"Changed native RNA predictions")
    native = read_json(NATIVE)
    design = directory/"design.gz"
    metadata = geo_design(design)
    titles,gsms = [metadata[k][0] for k in ("!Sample_title","!Sample_geo_accession")]
    with gzip.open(design,"rt") as stream:
        urls, = [row[1:] for row in csv.reader(stream,delimiter="\t") if row and row[0]=="!Sample_supplementary_file_1"]
    require(titles == ["Not induced",*[f"Day {d}" for d in range(1,6)]] and gsms == [f"GSM929160{j}" for j in range(1,7)],
            "Unexpected culture clock or accession")
    cohort,counts,detected = {},[],[]
    reference = None
    for day,(gsm,url) in enumerate(zip(gsms,urls,strict=True)):
        path = directory/url.split("/")[-1]
        require(path.name.startswith(gsm+"_"),"Supplement accession mismatch")
        names,total,positive,ncells = library(path)
        if reference is None:
            reference = names
        require(names==reference,"Changed Ensembl gene order across matrices")
        counts.append(total)
        detected.append(positive)
        cohort[day] = dict(gsm=gsm,file=path.name,url=url.replace("ftp://","https://"),sha256=sha(path),
                           cells=ncells,gene_expression_UMI=int(total.sum()))
    matrix = np.stack(counts,axis=1)
    positions = {v.split(".")[0]:i for i,v in enumerate(reference)}
    require(len(positions)==len(reference),"Multiple Ensembl versions in one matrix")
    targets = {g:positions[v] for g,v in frozen["target_ids"].items() if v in positions}
    markers = {g:positions[v] for g,v in frozen["marker_ids"].items()}
    library_sizes = matrix.sum(axis=0)
    normalized,factors = normalize_counts(matrix,"median_ratio")
    outcomes = {}
    for day in range(1,6):
        ix = native["minutes"].index(day*1440)
        outcomes[day] = {}
        for method in ("whole_library","median_ratio"):
            def fold(i):
                if method=="whole_library":
                    return pairwise_log(matrix[i,[0,day]],library_sizes[[0,day]])
                return np.log2((normalized[i,day]+.5)/(normalized[i,0]+.5))
            require(all(min(matrix[i,[0,day]])>=10 for i in markers.values()),"Insufficient marker counts")
            measurements = {g:fold(i) for g,i in markers.items()}
            state = min(emt_coordinate(measurements),frozen["maximum_state"])
            records = {}
            for g,i in targets.items():
                if min(matrix[i,[0,day]]) < 10:
                    continue
                predictions = {name:a[g][ix] for name,a in native["models"].items()}
                predictions.update(constant=0.,clock_EMT=frozen["clock_predictions"][g][day-1],
                                   observed_EMT=predictions["native_weighted"]+frozen["slopes"][g]*state)
                records[g] = dict(paired_log2=[fold(i)],prediction=predictions)
            panels = {"all":sorted(set(records)-{"MYC"}),"historical":sorted(set(records)&set(frozen["historical"])),"MYC":["MYC"]}
            outcomes[day][method] = dict(marker_log2=measurements,capped_state=state,records=records,
                        panels={k:summarize_panel(records,v,"observed_EMT") for k,v in panels.items()})
    known = {**targets,**markers}
    return dict(outcomes=outcomes,cohorts=cohort,median_ratio_factors=factors.tolist(),design_sha256=sha(design),
                frozen_sha256=sha(OUT),counts={g:matrix[i].tolist() for g,i in known.items()},
                cells_detecting={g:[int(d[i]) for d in detected] for g,i in known.items()},reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("directory",type=Path)
    save(RESULTS/"lyon_emt_state_transfer.json.gz",score(cmd.parse_args().directory))
