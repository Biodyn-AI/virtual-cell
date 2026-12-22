"""Audit paired transport and run disjoint complete Carrera accessions on the registered reference."""
import argparse
from collections import defaultdict
import csv
import fcntl
import json
import math
from pathlib import Path
from statistics import median
import subprocess

from quantify_gupta_full_libraries import checksum
from stream_gupta_libraries import equivalent_transport, run
from zeisel_precursor import ROOT

REPORT=ROOT/"results/carrera_transport_audit.json"


def gene_tpm(table, mapping):
    values=defaultdict(float)
    with table.open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            values[mapping[row["target_id"]]]+=float(row["tpm"])
    return values


def audit(work):
    original=work/"quant/ERR4970268"
    alternative=work/"pilot-stream-ERR4970268"
    primary=json.loads((original/"identity.json").read_text())
    check=json.loads((alternative/"identity.json").read_text())
    rows=dict(csv.reader((work/"transcript-genes.tsv").read_text().splitlines(),delimiter="\t"))
    left,right=[gene_tpm(p/"abundance.tsv",rows) for p in (original,alternative)]
    expressed=[g for g in left if min(left[g],right[g])>=0.1]
    diffs=sorted(abs(math.log2(left[g]/right[g])) for g in expressed)
    reference_unchanged=all(primary[k]==check[k] for k in ("paired_spots","sra_sha256","index_sha256","extractor_sha256"))
    fragment_counts_unchanged=all(primary["run_info"][k]==check["run_info"][k]
                                   for k in ("n_processed","n_pseudoaligned","n_unique"))
    report=dict(accession="ERR4970268",scientific_workflow="stranded paired kallisto 0.50.1, Ensembl 109",
                gzip_threads=4,pilot_fifo_threads=2,production_threads=4,bytes_identical=equivalent_transport(primary,check),
                unchanged_source_index_and_spots=reference_unchanged,unchanged_assignment_counts=fragment_counts_unchanged,
                original_sha256=primary["abundance_sha256"],pilot_sha256=check["abundance_sha256"],
                assigned_counts={k:primary["run_info"][k] for k in ("n_processed","n_pseudoaligned","n_unique")},
                genes_above_0p1_TPM=len(expressed),median_absolute_log2_difference=median(diffs),
                p95_absolute_log2_difference=diffs[math.ceil(.95*len(diffs))-1],
                max_absolute_log2_difference=max(diffs),genes_above_0p01_log2=sum(v>.01 for v in diffs),
                transport_sha256=checksum(Path(__file__).with_name("stream_gupta_libraries.py")))
    REPORT.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print(report,flush=True)


def lane(work, accessions):
    objects=json.loads((work/"sra-objects.json").read_text())
    if not accessions or set(accessions)-objects.keys() or len(accessions)!=len(set(accessions)):
        raise ValueError("Unknown or duplicate accessions in lane")
    proof=json.loads(REPORT.read_text())
    if not proof["unchanged_source_index_and_spots"] or not proof["unchanged_assignment_counts"]:
        raise ValueError("Incomplete source or fragment-count validation")
    for accession in accessions:
        output=work/"quant"/accession
        with (work/(accession+".quant.lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            receipt=output/"identity.json"
            if receipt.exists():
                record=json.loads(receipt.read_text())
                if record["sra_original"]!=objects[accession] or record["abundance_sha256"]!=checksum(output/"abundance.tsv"):
                    raise ValueError("Existing completed output differs: "+accession)
                continue
            raw=work/(accession+".sra")
            if not raw.exists():
                partial=work/(accession+".sra.part")
                subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","3","--retry-all-errors",
                                "--connect-timeout","15","--max-time","3600","--continue-at","-","--output",partial,
                                objects[accession]["url"]],check=True)
                partial.rename(raw)
            run(work,raw,accession,work/"ena_samples.tsv",output,4)
            raw.unlink()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("--accessions",nargs="+")
    cli.add_argument("--audit",action="store_true")
    args=cli.parse_args()
    if bool(args.accessions)==args.audit:
        cli.error("Choose --audit or --accessions")
    if args.audit:
        audit(args.work.resolve())
    else:
        lane(args.work.resolve(),args.accessions)
