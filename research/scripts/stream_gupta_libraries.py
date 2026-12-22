"""Supply the same validated full pairs directly to kallisto through two named pipes."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

from quantify_gupta_full_libraries import checksum, source_integrity, split_pairs


def pipe_pairs(stream, accession, folder, command):
    paths = [folder/f"mate{i}.fq" for i in (1,2)]
    for path in paths:
        os.mkfifo(path)
    # kallisto reads the first mate before opening the second FIFO. The two independent
    # cat processes let the producer start both streams immediately and keep memory bounded.
    with subprocess.Popen([*command,*paths]) as consumer:
        relays = [subprocess.Popen(["sh","-c",'exec cat > "$1"',"mate",path],
                                   stdin=subprocess.PIPE) for path in paths]

        # gzread may fill its internal buffer before opening mate two. Enlarge each
        # relay pipe so the producer can prime the first reader without blocking on the second.
        if hasattr(fcntl, "F_SETPIPE_SZ"):
            for relay in relays:
                fcntl.fcntl(relay.stdin.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)

        def release_failed_readers():
            if consumer.wait():
                for relay in relays:
                    relay.terminate()

        watcher = threading.Thread(target=release_failed_readers,daemon=True)
        watcher.start()
        try:
            count = split_pairs(stream,[r.stdin for r in relays],accession)
            for relay in relays:
                relay.stdin.close()
            if any(r.wait() for r in relays) or consumer.wait():
                raise RuntimeError("A paired stream or quantification process failed")
        except BaseException:
            for relay in relays:
                relay.terminate()
                relay.wait()
            consumer.terminate()
            consumer.wait()
            raise
        return count


def equivalent_transport(old, new):
    """Require identical source, reference, read allocation, and every abundance-table byte."""
    checks = ("sra_sha256", "index_sha256", "paired_spots", "abundance_sha256")
    metrics = ("n_processed", "n_pseudoaligned", "n_unique")
    return (all(old[k]==new[k] for k in checks) and
            all(old["run_info"][k]==new["run_info"][k] for k in metrics))


def run(work, raw, accession, ena, output, threads):
    with ena.open() as stream:
        rows = [r for r in csv.DictReader(stream,delimiter="\t") if r["run_accession"]==accession]
    if len(rows)!=1:
        raise ValueError("Unexpected ENA run")
    expected = json.loads((work/"sra-objects.json").read_text())[accession]
    source = source_integrity(raw,expected)
    index = json.loads((work/"index.json").read_text())
    kallisto = work/"kallisto/kallisto"
    fastq_dump = work/"sratoolkit.3.2.1-ubuntu64/bin/fastq-dump"
    if checksum(kallisto)!=index["kallisto_sha256"] or checksum(work/"GRCh38-109.idx")!=index["index_sha256"]:
        raise ValueError("Index or quantifier differs from the registered workflow")
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work,prefix=accession+"-fifo-") as folder:
        command=[kallisto,"quant","-i",work/"GRCh38-109.idx","-o",output,"--rf-stranded",
                 "--plaintext","-t",str(threads)]
        with subprocess.Popen([fastq_dump,"--split-spot","--stdout","--skip-technical",
                               "--defline-seq","@"+accession+".$si/$ri","--defline-qual","+",raw],
                              stdout=subprocess.PIPE,cwd=folder) as reads:
            try:
                count=pipe_pairs(reads.stdout,accession,Path(folder),command)
            finally:
                reads.stdout.close()
            if reads.wait():
                raise RuntimeError("Source extraction failed")
    qc=json.loads((output/"run_info.json").read_text())
    if 2*count!=int(rows[0]["read_count"]) or qc["n_processed"]!=count:
        raise ValueError("Incomplete paired source or quantification")
    receipt=dict(sample=rows[0],paired_spots=count,sra_sha256=source["sha256"],sra_md5=source["md5"],
                 sra_original=expected,extractor_sha256=checksum(fastq_dump),
                 quantifier="kallisto 0.50.1 paired RF",transport="validated paired FIFOs",
                 index_sha256=index["index_sha256"],abundance_sha256=checksum(output/"abundance.tsv"),run_info=qc)
    (output/"identity.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(accession,count,qc["p_pseudoaligned"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("accession")
    cli.add_argument("raw",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--threads",type=int,default=2)
    args=cli.parse_args()
    if args.threads not in (2,4):
        cli.error("Use two or four mapping threads")
    run(args.work.resolve(),args.raw.resolve(),args.accession,args.work.resolve()/"ena_samples.tsv",
        args.output.resolve(),args.threads)
