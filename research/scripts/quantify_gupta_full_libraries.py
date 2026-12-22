"""Quantify complete E-MTAB-9881 paired libraries against a pinned Ensembl 109 transcriptome."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

CHROMS = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}
FASTA = {"Homo_sapiens.GRCh38.cdna.all.fa.gz": "0ca505765af8704eb9cfc4b948170d8bd32826d1d3044f3f5c49c063d6809a64",
         "Homo_sapiens.GRCh38.ncrna.fa.gz": "55d9e5dc9b7f9674f25f8893691155a0ee6115bf031d942f17168eebab05755e"}


def checksum(path, kind="sha256"):
    checksummer = hashlib.new(kind)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksummer.update(block)
    return checksummer.hexdigest()


def source_integrity(path, registered, chunk=1 << 23):
    """Check the NCBI object store's 8 MiB multipart ETag and retain whole-file digests."""
    md5, full_sha, leaves = hashlib.md5(), hashlib.sha256(), []
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(chunk), b""):
            md5.update(part)
            full_sha.update(part)
            leaves.append(hashlib.md5(part).digest())
    actual = (hashlib.md5(b"".join(leaves)).hexdigest()+"-"+str(len(leaves))
              if "-" in registered["etag"] else md5.hexdigest())
    if path.stat().st_size != registered["bytes"] or actual != registered["etag"]:
        raise ValueError("SRA bytes differ from the registered original object: "+path.name)
    return dict(sha256=full_sha.hexdigest(),md5=md5.hexdigest(),etag=actual,bytes=path.stat().st_size)


def reference_entries(stream):
    """Accept canonical GRCh38 chromosomes and retain the original versioned transcript ID."""
    tx, gene, sequence = None, None, []
    for line in stream:
        if line.startswith(b">"):
            if tx:
                yield tx, gene, b"".join(sequence)
            fields = line[1:].decode().split()
            location = fields[2].split(":")
            tx, gene, sequence = None, None, []
            if location[:2] == ["chromosome", "GRCh38"] and location[2] in CHROMS:
                tx = fields[0]
                symbol = next(x for x in fields if x.startswith("gene:"))
                gene = symbol[5:].split(".")[0]
        elif tx:
            sequence.append(line.strip())
    if tx:
        yield tx, gene, b"".join(sequence)


def build_index(work):
    seen = set()
    genes = set()
    with gzip.open(work/"canonical-transcripts.fa.gz", "wb") as fasta, (work/"transcript-genes.tsv").open("w") as mapping:
        for name, expected in FASTA.items():
            source = work/name
            if checksum(source) != expected:
                raise ValueError("Ensembl reference digest differs: "+name)
            with gzip.open(source, "rb") as file:
                for tx, gene, sequence in reference_entries(file):
                    if tx in seen or not gene.startswith("ENSG") or not sequence:
                        raise ValueError("Invalid transcript "+tx)
                    seen.add(tx)
                    genes.add(gene)
                    fasta.write(b">"+tx.encode()+b"\n"+sequence+b"\n")
                    mapping.write(tx+"\t"+gene+"\n")
    kallisto = work/"kallisto/kallisto"
    subprocess.run([kallisto, "index", "-i", work/"GRCh38-109.idx", "-t", "3", work/"canonical-transcripts.fa.gz"],
                   check=True, cwd=work)
    identity = dict(ensembl_release=109, assembly="GRCh38 primary chromosomes", reference_sha256=FASTA,
                    transcript_count=len(seen), gene_count=len(genes), mapping_sha256=checksum(work/"transcript-genes.tsv"),
                    index_sha256=checksum(work/"GRCh38-109.idx"), kallisto_sha256=checksum(kallisto))
    (work/"index.json").write_text(json.dumps(identity, sort_keys=True, indent=2)+"\n")
    print(identity, flush=True)


def split_pairs(stream, writers, accession):
    """Validate both mate names, spot order and all four lines before writing a spot."""
    count = 0
    prefix = b"@"+accession.encode()+b"."
    while True:
        first = stream.readline()
        if not first:
            return count
        count += 1
        expected = prefix+str(count).encode()
        for i, writer in enumerate(writers, start=1):
            header = first if i == 1 else stream.readline()
            sequence, separator, quality = stream.readline(), stream.readline(), stream.readline()
            if (header.rstrip() != expected+b"/"+str(i).encode() or separator.rstrip() != b"+" or
                len(sequence) <= 1 or len(sequence) != len(quality)):
                raise ValueError(f"Invalid paired FASTQ record at {accession} spot {count}, mate {i}")
            writer.write(header+sequence+separator+quality)


def quantify(work, accession, ena, output):
    with ena.open() as tab:
        rows = [r for r in csv.DictReader(tab, delimiter="\t") if r["run_accession"] == accession]
    if len(rows) != 1:
        raise ValueError("Expected one ENA run")
    sample = rows[0]
    output.mkdir(parents=True, exist_ok=True)
    raw = work/(accession+".sra")
    expected = json.loads((work/"sra-objects.json").read_text())[accession]
    source = source_integrity(raw, expected)
    fastq_dump = work/"sratoolkit.3.2.1-ubuntu64/bin/fastq-dump"
    kallisto = work/"kallisto/kallisto"
    index = json.loads((work/"index.json").read_text())
    if checksum(work/"GRCh38-109.idx") != index["index_sha256"] or checksum(kallisto) != index["kallisto_sha256"]:
        raise ValueError("Index or quantifier differs from registration")
    # Each run has its own compressed scratch reads. Keep bulk intermediates on tmpfs.
    with tempfile.TemporaryDirectory(dir=work, prefix=accession+"-reads-") as folder:
        scratch = Path(folder)
        mates = [scratch/(accession+f"_{i}.fq.gz") for i in (1, 2)]
        with mates[0].open("wb") as file1, mates[1].open("wb") as file2:
            compressors = [subprocess.Popen(["gzip", "-1", "-c"], stdin=subprocess.PIPE, stdout=dest)
                           for dest in (file1, file2)]
            with subprocess.Popen([fastq_dump, "--split-spot", "--stdout", "--skip-technical",
                                   "--defline-seq", "@"+accession+".$si/$ri",
                                   "--defline-qual", "+", raw], stdout=subprocess.PIPE, cwd=scratch) as reads:
                try:
                    count = split_pairs(reads.stdout, [c.stdin for c in compressors], accession)
                finally:
                    reads.stdout.close()
                    for c in compressors:
                        c.stdin.close()
                    exits = [c.wait() for c in compressors]
                if reads.wait() or any(exits):
                    raise RuntimeError("Sequence extraction or compression failed")
        if 2*count != int(sample["read_count"]):
            raise ValueError(f"ENA count and validated read pairs disagree ({count} spots)")
        subprocess.run([kallisto, "quant", "-i", work/"GRCh38-109.idx", "-o", output, "--rf-stranded",
                        "--plaintext", "-t", "4", *mates], check=True, cwd=scratch)
    qc = json.loads((output/"run_info.json").read_text())
    if qc["n_processed"] != count:
        raise ValueError("kallisto did not process all validated spots")
    identity = dict(sample=sample, paired_spots=count, sra_sha256=source["sha256"], sra_md5=source["md5"],
                    sra_original=expected,
                    extractor_sha256=checksum(fastq_dump), quantifier="kallisto 0.50.1 paired RF",
                    index_sha256=index["index_sha256"],
                    abundance_sha256=checksum(output/"abundance.tsv"), run_info=qc)
    (output/"identity.json").write_text(json.dumps(identity, sort_keys=True, indent=2)+"\n")
    print(accession, count, qc["p_pseudoaligned"], flush=True)


def batch(work, ena, output):
    objects = json.loads((work/"sra-objects.json").read_text())
    expected_runs = {f"ERR{i}" for i in range(4970268,4970280)}
    if set(objects) != expected_runs:
        raise ValueError("Incomplete original object registration")
    for run in sorted(expected_runs):
        product = output/run
        receipt = product/"identity.json"
        if receipt.exists():
            info = json.loads(receipt.read_text())
            if info["abundance_sha256"] != checksum(product/"abundance.tsv") or info["sra_original"] != objects[run]:
                raise ValueError("Existing quantification receipt differs: "+run)
            continue
        raw = work/(run+".sra")
        if not raw.exists():
            partial = work/(run+".sra.part")
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                            "--retry-all-errors", "--connect-timeout", "15", "--max-time", "3600",
                            "--continue-at", "-", "--output", partial, objects[run]["url"]], check=True)
            partial.rename(raw)
        quantify(work, run, ena, product)
        # The source is public and checksummed, with an independent full USB transfer.
        # Free the single-library tmpfs staging file only after a completed receipt.
        raw.unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--run", choices=[f"ERR{i}" for i in range(4970268, 4970280)])
    cli.add_argument("--all", action="store_true", help="Acquire and quantify all twelve full libraries serially")
    cli.add_argument("--ena", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.run or args.all:
        if args.run and args.all:
            cli.error("Choose --run or --all")
        if not args.output or not args.ena:
            cli.error("--ena and --output are required for quantification")
        if args.all:
            batch(args.work.resolve(), args.ena.resolve(), args.output.resolve())
        else:
            quantify(args.work.resolve(), args.run, args.ena.resolve(), args.output.resolve())
    else:
        build_index(args.work.resolve())
