"""Compare the late MYC protein/RNA contrast to unambiguously mapped reference genes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from statistics import mean, median, quantiles

from audit_myc_rppa_arms import ANNOTATION, MATRIX_SHA256, MATRIX_SIZE, MATRIX_URL, download
from score_dusp6_gse152409 import GENES_SHA, GENES_URL, get

ROOT = Path(__file__).resolve().parents[1]
MODIFIED = re.compile(r"cleav|acetyl|methyl|ubiquit|phospho|_p[sty]\d", re.I)


def reference_antibodies(annotation):
    candidates = defaultdict(list)
    for row in annotation:
        gene = row["Symbols"]
        name = row["MDD_style"].replace("\\_", "_")
        if re.fullmatch(r"[A-Z][A-Z0-9-]*", gene) and gene!="NA" and row["Sites"]=="NA" and not MODIFIED.search(name):
            candidates[gene].append(name)
    return {gene: names[0] for gene, names in candidates.items() if len(names)==1}


def center_target(rows, threshold):
    # Median centering subtracts a hypothetical common scale shift on the log scale.
    residuals = {g: r["protein_log2"]-math.log2(r["rna_fold"]) for g,r in rows.items()}
    references = sorted(g for g,r in rows.items() if g!="MYC" and r["min_mean_tpm"]>=threshold)
    if not references or rows["MYC"]["min_mean_tpm"] < threshold:
        raise ValueError("Missing target or reference RNA at the requested threshold")
    values = [residuals[g] for g in references]
    center = median(values)
    target = residuals["MYC"]
    return dict(reference_genes=references, reference_median_fold=math.exp2(center),
                reference_quartile_folds=[math.exp2(x) for x in quantiles(values,n=4,method="inclusive")],
                MYC_raw_fold=math.exp2(target), MYC_relative_to_panel_median=math.exp2(target-center),
                reference_fraction_at_or_below_MYC=mean(value<=target for value in values))


def main():
    prior = json.loads((ROOT/"results/myc_late_rna_evaluation.json").read_bytes())
    annotation = list(csv.DictReader(io.StringIO(download(*ANNOTATION).decode())))
    antibodies = reference_antibodies(annotation)
    table = list(csv.DictReader(io.StringIO(download(MATRIX_URL,MATRIX_SIZE,MATRIX_SHA256).decode())))
    proteins = {r["antibody"]:r for r in table}
    if len(proteins)!=len(table):
        raise ValueError("Duplicate RPPA antibody rows")
    body = get(GENES_URL, 4443938)
    if sha256(body).hexdigest()!=GENES_SHA:
        raise ValueError("Unexpected GENCODE v24 transcript annotation")
    gene_ids = defaultdict(set)
    transcripts = defaultdict(set)
    for line in gzip.decompress(body).splitlines():
        fields=line.decode().split("\t")
        gene=fields[1]
        if gene in antibodies and antibodies[gene] in proteins:
            gene_ids[gene].add(fields[0])
            transcripts[gene].add(fields[4])
    valid = {g: next(iter(ids)) for g,ids in gene_ids.items() if len(ids)==1}
    def get_library(entry):
        gsm, meta = entry
        compressed = get(meta["url"], 8*1024**2)
        if sha256(compressed).hexdigest()!=meta["sha256"]:
            raise ValueError("Gross RNA file changed for "+gsm)
        found=defaultdict(dict)
        with gzip.open(io.BytesIO(compressed),"rt") as stream:
            reader=csv.reader(stream, delimiter="\t")
            if next(reader)!=["target_id","length","eff_length","est_counts","tpm"]:
                raise ValueError("Unexpected transcript table header")
            for row in reader:
                tags=row[0].split("|")
                if len(tags)<6 or tags[5] not in valid:
                    continue
                gene=tags[5]
                if tags[1]!=valid[gene] or tags[0] in found[gene]:
                    raise ValueError("Duplicate or inconsistent transcript identity")
                found[gene][tags[0]]=float(row[4])
        values={g: math.fsum(items.values()) for g,items in found.items() if set(items)==transcripts[g]}
        if not math.isclose(values["MYC"],meta["total_TPM"],rel_tol=1e-12):
            raise ValueError("Original MYC normalized quantity did not replay")
        return gsm, values
    with ThreadPoolExecutor(max_workers=3) as pool:
        libraries=dict(pool.map(get_library,prior["samples"].items()))
    shared=set.intersection(*(set(s) for s in libraries.values()))
    output={}
    for cohort, groups in prior["groups"].items():
        for group in groups:
            hour=group["hour"]
            rows={}
            for gene in sorted(shared):
                control,treated=[mean(libraries[str(i)][gene] for i in group[arm]) for arm in ("PBS","EGF")]
                if min(control,treated)<=0:
                    continue
                antibody=antibodies[gene]
                protein=proteins[antibody]
                contrast=float(protein[f"EGF_{hour}"])-float(protein[f"PBS_{hour}"])
                if math.isfinite(contrast):
                    rows[gene]=dict(antibody=antibody,rna_fold=treated/control,protein_log2=contrast,
                                    min_mean_tpm=min(control,treated))
            if not math.isclose(rows["MYC"]["rna_fold"],group["RNA_fold"],rel_tol=1e-12):
                raise ValueError("MYC treatment contrast did not replay")
            output[f"{cohort}_{hour}h"]=dict(genes=rows,above_one=center_target(rows,1),above_ten=center_target(rows,10))
    report=dict(annotation_sha256=ANNOTATION[2],matrix_sha256=MATRIX_SHA256,gencode_sha256=GENES_SHA,
                sample_sha256={gsm:s["sha256"] for gsm,s in prior["samples"].items()},cohorts=output)
    body=(json.dumps(report,allow_nan=False,separators=(",",":"))+"\n").encode()
    with (ROOT/"results/myc_protein_per_rna_reference_panel.json.gz").open("xb") as stream:
        stream.write(gzip.compress(body,mtime=0))


if __name__ == "__main__":
    main()
