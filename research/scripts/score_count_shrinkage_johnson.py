"""Transfer Cook's fixed withdrawal rule to Johnson MCF10A using only controls available at removal."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import numpy as np
from count_shrinkage_withdrawal import predict, reliability
from cross_line_withdrawal import hash_file, read, save


def source_arrays(directory):
    accession = {}
    for path in sorted(directory.glob("*_series_matrix.txt.gz")):
        with gzip.open(path,"rt") as stream:
            rows = {row[0]: row[1:] for row in csv.reader(stream, delimiter="\t")
                    if row and row[0] in ("!Sample_title","!Sample_geo_accession")}
        accession.update(zip(rows["!Sample_title"],rows["!Sample_geo_accession"]))
    with gzip.open(directory/"GSE145850_Rep2_FPKM.txt.gz","rt") as stream:
        symbol_ids, ids_symbols = defaultdict(set), defaultdict(set)
        for row in csv.DictReader(stream, delimiter="\t"):
            symbol, ident = row["Gene_Symbol"], row["Gene_ID"]
            symbol_ids[symbol].add(ident)
            ids_symbols[ident].add(symbol)
    with gzip.open(directory/"GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz","rt") as stream:
        rows = csv.reader(stream, delimiter="\t")
        _, *header = next(rows)
        names = [f"{condition}_Rep{rep}" for condition in ("Untreated_D2","4dTGFB","10dTGFB") for rep in (1,2)]
        columns = [header.index(accession[name])+1 for name in names]
        ids, counts = [], []
        for row in rows:
            ids.append(row[0])
            counts.append([int(row[c]) for c in columns])
    id_index = {symbol: ix for ix,ident in enumerate(ids) for symbol in ids_symbols[ident]
                if len(ids_symbols[ident]) == len(symbol_ids[symbol]) == 1}
    return np.array(counts), id_index


def paired_anchors(counts):
    """Mean log fold and sampling variance for two independent paired replicate libraries."""
    if counts.ndim != 2 or counts.shape[1] != 4 or counts.min()<0 or counts.sum(axis=0).min()<=0:
        raise ValueError("Expected four nonnegative, positive-depth libraries")
    have = counts.min(axis=1)>0
    normalized = np.log2(counts[have]/counts.sum(axis=0))
    raw = np.zeros(len(counts))
    raw[have] = (normalized[:,2:]-normalized[:,:2]).mean(axis=1)
    variance = np.full(len(counts),np.inf)
    # Each replicate contributes one-half of the measured effect and one-quarter of its variance.
    variance[have] = (1/counts[have]-1/counts.sum(axis=0)).sum(axis=1)/(4*np.log(2)**2)
    prior, weight = reliability(raw,variance,counts.min(axis=1)>=10)
    return raw, weight, prior


def evaluate(directory, johnson_scores, cook_scores):
    frozen, cook = read(johnson_scores), read(cook_scores)
    for name, expected in frozen["source_sha256"].items():
        if name.startswith("johnson/") and hash_file(directory/Path(name).name) != expected:
            raise ValueError("Johnson data changed "+name)
    counts, index = source_arrays(directory)
    rules = cook["all_Cook_rules_for_external_use"]["TGFB1"]
    summary = {}
    for on, columns in (("4",[0,1,2,3]),("10",[0,1,4,5])):
        raw, weight, prior = paired_anchors(counts[:,columns])
        # Only the seed uses day-two controls. For scoring, retain the primary
        # reference interpolated between the two controls at the withdrawal clock.
        reference = frozen["primary"]["Johnson"]["measured_start"]["records"][on]
        seed_reference = frozen["sensitivity"]["Johnson_day2"]["measured_start"]["records"][on]
        days = sorted(map(int,reference))
        genes = sorted(reference[str(days[0])])
        if any(sorted(reference[str(d)]) != genes for d in days):
            raise ValueError("Inconsistent time-course gene panel")
        ix = [index[g] for g in genes]
        seed, retained = raw[ix], weight[ix]
        if not np.allclose(seed,[seed_reference[str(days[0])][g]["persistence"] for g in genes], atol=1e-12,rtol=0.):
            raise ValueError("Time-available Johnson starting effects failed independent replay")
        observed = np.array([[reference[str(d)][g]["observed"] for g in genes] for d in days])
        methods = {"untreated":np.zeros_like(observed),"half_amplitude":predict(seed,days,"fraction_0.5"),
                   "count_aware_half":predict(seed*retained,days,"fraction_0.5"),
                   "Cook_raw":predict(seed,days,rules["raw"]),"Cook_count_aware":predict(seed*retained,days,rules["shrunk"]),
                   "raw_at_Cook_count_aware_rule":predict(seed,days,rules["shrunk"]),
                   "count_aware_at_Cook_raw_rule":predict(seed*retained,days,rules["raw"]),
                   "MCF10A_duration":predict(seed,days,f"days_{float(on)/2:g}")}
        summary[on] = {"genes":len(genes),"days_off":days,"prior_variance":prior,"median_reliability":float(np.median(retained)),
                       "clock_mae":{name:abs(values-observed).mean(axis=1).tolist() for name,values in methods.items()}}
    total = {method:float(np.mean([stage["clock_mae"][method] for stage in summary.values()])) for method in methods}
    return {"durations":summary,"equal_duration_clock_MAE":total,"Cook_rules":rules,"Cook_results_sha256":hash_file(cook_scores),
            "Johnson_scores_sha256":hash_file(johnson_scores),"script_sha256":hash_file(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("johnson_directory","johnson_scores","cook_scores","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    save(args.output,evaluate(args.johnson_directory,args.johnson_scores,args.cook_scores))
