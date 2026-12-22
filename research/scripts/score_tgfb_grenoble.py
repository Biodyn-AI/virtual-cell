"""Freeze an array observation scale and evaluate the pre-existing native model in Grenoble."""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from freeze_tgfb_lab_consensus import OUT
from score_flat90_transfer import REG, RESULTS, require, read_json, save, sha
from score_tgfb_cross_lab import geo_design
from score_tgfb_lab_consensus import SEAL, scored

FROZEN = RESULTS/"tgfb_grenoble_array_forecast.json.gz"
PLAN = Path(__file__).resolve().parents[1]/"docs/TGFB_GRENOBLE_ARRAY_PLAN.md"


def array_scale(clocks):
    """The L1 fit is a weighted median of observed/predicted, with |prediction| as weight."""
    weighted = []
    for rows in clocks:
        require(rows and all(math.isfinite(v) for row in rows for v in row),"Empty or invalid array clock")
        weighted.extend((obs/pred,abs(pred)/len(rows)) for pred,obs in rows if pred)
    if not weighted:
        return 0.
    half = math.fsum(w for _,w in weighted)/2
    # Sum equal ratios together so repeated identical probes cannot move an exact half boundary.
    mass = defaultdict(list)
    for ratio,w in weighted:
        mass[ratio].append(w)
    accumulated = []
    for ratio in sorted(mass):
        accumulated.extend(mass[ratio])
        if math.fsum(accumulated)>=half:
            return max(0.,min(1.,ratio))
    raise ValueError("Could not find a finite median")


def freeze():
    require(sha(OUT)==SEAL,"Changed native forecasts")
    trained=RESULTS/"tgfb_lab_consensus_independent.json.gz"
    mgh=read_json(trained)["studies"]["MGH"]
    scale=array_scale([[(v["prediction"]["native_consensus"],v["observed"]) for v in point["records"].values()]
                       for point in mgh.values()])
    cell=read_json(OUT)
    day={g:{**{k:row[k] for k in ("constant","native_weighted","native_consensus","reduced_consensus")},
                "half_native":row["native_consensus"]/2,"MGH_scaled":row["native_consensus"]*scale}
         for g,row in cell["days"]["3"].items()}
    return dict(day3=day,scale=scale,historical=cell["historical"],remainder=cell["remainder"],
                native_sha256=SEAL,MGH_sha256=sha(trained),plan_sha256=sha(PLAN))


def score(directory, expected):
    require(sha(FROZEN)==expected,"Changed Grenoble freeze")
    forecast=read_json(FROZEN)
    matrix=directory/"GSE28569_series_matrix.txt.gz"
    array=directory/"GPL6480.annot.gz"
    hgnc=directory/"Boston-audit-HGNC-complete-set.txt.gz"
    require(sha(matrix)=="72692f3ea282d784620c94e5fb0fe8761c1fe19f262fdebf10bf998ba3c990b7"
            and sha(array)=="aacec81b2d95f183f0827b43e769388a92917811b81920c13ecc8fe148c5a3ab"
            and sha(hgnc)=="3ebe03fb037508f8f0c2f9343b69a0a0976df33b9226fe4773693cd4c6e6aa39","Changed physical inputs")
    samples=["GSM707310","GSM707311","GSM707314","GSM707315"]
    design=geo_design(matrix)
    offsets=[design["!Sample_geo_accession"][0].index(g) for g in samples]
    require([design["!Sample_description"][0][i] for i in offsets]==["WT-1","TGF-1","WT-2","TGF-2"],"Unexpected culture design")
    registration=read_json(REG)["genes"]
    by_entrez={}
    with gzip.open(hgnc,"rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            g=row["symbol"]
            if g in forecast["day3"] and row["status"]=="Approved":
                require(registration[g]["id"]==row["ensembl_gene_id"] and row["entrez_id"] not in by_entrez,"Gene identity mismatch")
                by_entrez[row["entrez_id"]]=g
    probes={}
    with gzip.open(array,"rt") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                break
        for row in csv.DictReader(f,delimiter="\t"):
            gene=by_entrez.get(row["Gene ID"])
            if gene and row["Gene symbol"] in registration[gene]["accepted_symbols"]:
                require(row["ID"] not in probes, "Repeated platform probe")
                probes[row["ID"]]=gene
    values=defaultdict(dict)
    with gzip.open(matrix,"rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
        for row in csv.DictReader(f,delimiter="\t"):
            probe=row["ID_REF"]
            if probe in probes:
                gene=probes[probe]
                require(probe not in values[gene],"Repeated measured probe")
                vals=[float(row[s]) for s in samples]
                require(all(math.isfinite(v) for v in vals), "Invalid array signal")
                values[gene][probe]=vals
    require(sum(len(v) for v in values.values())>0,"No matched probe")
    records={}
    for gene,block in values.items():
        changes=[median(v[i+1]-v[i] for v in block.values()) for i in (0,2)]
        records[gene]=dict(observed=mean(changes), passage_log2=changes, probes=len(block))
    groups={"all":forecast["day3"],"historical":forecast["historical"],"remainder":forecast["remainder"]}
    primary=scored(records,forecast["day3"],groups)
    separate=[scored({g:{"observed":v["passage_log2"][i]} for g,v in records.items()},forecast["day3"],groups)["panels"]
              for i in (0,1)]
    single=scored({g:v for g,v in records.items() if v["probes"]==1},forecast["day3"],groups)["panels"]
    return dict(primary=primary,passage_panels=separate,single_probe_panels=single,probe_values=values, sample_order=samples,
                forecast_sha256=expected,source_sha256={p.name:sha(p) for p in (hgnc,matrix,array)},
                matched_probes=sum(map(len,values.values())), enrolled_probes=len(probes),scale=forecast["scale"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?")
    parser.add_argument("--frozen-sha")
    args=parser.parse_args()
    if args.directory:
        save(RESULTS/"tgfb_grenoble_array_transfer.json.gz",score(args.directory,args.frozen_sha))
    else:
        save(FROZEN,freeze())
        print(sha(FROZEN))
