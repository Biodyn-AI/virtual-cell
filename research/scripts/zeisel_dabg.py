"""Recover Zeisel probe detection evidence from the vendor pipeline and original CELs."""
import argparse
from array import array
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import shutil
import subprocess
import tarfile
import tempfile

from quantify_gupta_full_libraries import checksum
from score_exon_rna_transfer import CONFIG, matrix_signals, sample_groups
from zeisel_intron_aggregation_sensitivity import upper_fc
from zeisel_precursor import MISSES, ROOT, SOURCES

PGF = "HuEx-1_0-st-v2.r2.pgf.gz"
RAW_SHA = "cda0a89c6a65bad0b56f44bc559b836411d1a4efbe66a6bf04ec87ad8770524f"
APT_SHA = "d48d5c9582199765fcb20eae44ebfd5c231c1490022e80bac212842372930ea0"
PGF_SHA = "bdb3036cd3051dd2a42116c516b4fe260495432d94ab7404ba6191d3ad460d76"


def background_design(source, dest):
    selected, probes = set(), set()
    current = None
    wrote_header = False
    for line in source:
        if line.startswith(("#%chip_type=", "#%lib_set_name=", "#%lib_set_version=")):
            dest.write(line.rstrip()+"\n")
        if line[:1].isdigit():
            if not wrote_header:
                dest.write("probe_id\tprobeset_id\tgc_count\n")
                wrote_header = True
            probe_set, kind = line.rstrip().split("\t")[:2]
            current = probe_set if kind == "control->bgp->antigenomic" else None
            if current:
                selected.add(current)
        elif current and line.startswith("\t\t"):
            probe, probe_type, gc = line.strip().split("\t")[:3]
            if probe in probes or probe_type != "pm:st" or not 0 <= int(gc) <= 25:
                raise ValueError("Unexpected anti-genomic control probe")
            probes.add(probe)
            dest.write(f"{probe}\t{current}\t{gc}\n")
    return len(selected), len(probes)


def bh_limit(p_values):
    ordered = sorted(p_values)
    cutoff = None
    for i,p in enumerate(ordered,1):
        if p <= .05*i/len(ordered):
            cutoff = p
    return cutoff


def endpoint_evidence(probes, values, probabilities, cutoffs, times):
    present = {}
    for p in probes:
        signal, prob = values.get(p), probabilities.get(p)
        if signal is None or prob is None:
            continue
        present[p] = []
        for t in range(len(times)):
            indices = range(3*t,3*t+3)
            detected = all(cutoffs[i] is not None and prob[i] is not None and prob[i] <= cutoffs[i]
                           for i in indices)
            value = mean(signal[i] for i in indices)
            present[p].append(value if detected and value>8 else None)
    summaries = {"n_probes":[], "median_log2":[], "upper_log2":[]}
    for t in range(len(times)):
        folds = [math.log2(row[t]/row[0]) for row in present.values() if row[t] is not None and row[0] is not None]
        summaries["n_probes"].append(len(folds))
        summaries["median_log2"].append(median(folds) if len(folds)>=4 else None)
        summaries["upper_log2"].append(upper_fc(folds) if len(folds)>=4 else None)
    return summaries


def platform_universes(raw, dest):
    platform = raw/"HuEx-1_0-st-v2.na24.hg18.probeset.csv.gz"
    if checksum(platform)!=SOURCES[platform.name] or checksum(raw/"kgXref.txt.gz")!=SOURCES["kgXref.txt.gz"]:
        raise ValueError("Platform annotation or knownGene symbol crosswalk changed")
    with gzip.open(raw/"kgXref.txt.gz","rt") as file:
        known = {row[4] for row in csv.reader(file,delimiter="\t") if row[4]}
    main, unique, clusters = array("I"), array("I"), array("I")
    assigned = set()
    with gzip.open(platform,"rt") as stream:
        reader = csv.DictReader(line for line in stream if not line.startswith("#"))
        for row in reader:
            if row["probeset_type"]!="main":
                continue
            p, cluster = int(row["probeset_id"]), int(row["transcript_cluster_id"])
            main.append(p)
            if row["crosshyb_type"]=="1":
                unique.append(p)
                clusters.append(cluster)
            terms = [term.split(" // ") for term in row["gene_assignment"].split(" /// ")]
            if any(len(term)>1 and term[1] in known for term in terms):
                assigned.add(cluster)
    mask = bytearray(max(main)+1)
    for p in main:
        mask[p] = 1
    for p,c in zip(unique,clusters):
        if c in assigned:
            mask[p] = 2
    dest.write_bytes(mask)
    return {"all_main":len(main),"unique_known_clusters":mask.count(2)}


def examine(table, mask, desired):
    values = {"all_main":array("d"),"unique_known_clusters":array("d")}
    selected = {}
    with table.open() as file:
        reader = csv.reader((line for line in file if not line.startswith("#")),delimiter="\t")
        names = next(reader)
        if len(names)!=2 or names[0]!="probeset_id":
            raise ValueError("Unexpected single-array vendor output")
        for row in reader:
            p = int(row[0])
            value = float(row[1])
            if not math.isfinite(value) or not 0<=value<=1:
                raise ValueError("Invalid DABG probability")
            universe = mask[p] if 0<=p<len(mask) else 0
            if universe:
                values["all_main"].append(value)
                if universe==2:
                    values["unique_known_clusters"].append(value)
            if row[0] in desired:
                if row[0] in selected:
                    raise ValueError("Duplicate probe-set p-value")
                selected[row[0]] = value
    return dict(sample_column=names[1], p=selected, universe_n={k:len(v) for k,v in values.items()},
                bh_5pct={k:bh_limit(v) for k,v in values.items()},vendor_table_sha256=checksum(table))


def vendor_record(work,sample,mask,desired):
    """Keep one native CEL and probability table in scratch, and save reproducible inputs."""
    if checksum(work/"apt-probeset-summarize")!=APT_SHA:
        raise ValueError("Unexpected Affymetrix executable")
    with tarfile.open(work/"GSE24391_RAW.tar") as archive:
        compressed=archive.extractfile(sample+".CEL.gz").read()
    with tempfile.TemporaryDirectory(dir=work,prefix=sample+"-") as folder:
        scratch=Path(folder)
        cel=scratch/(sample+".CEL")
        cel.write_bytes(gzip.decompress(compressed))
        command=[work/"apt-probeset-summarize","--analysis","dabg","--pgf-file",work/"HuEx-1_0-st-v2.r2.pgf",
                 "--clf-file",work/"HuEx-1_0-st-v2.r2.clf","--bgp-file",work/"anti-genomic.bgp",
                 "--use-disk","false","--out-dir",scratch,"--temp-dir",scratch,cel.name]
        with (scratch/"run.log").open("w") as log:
            completed=subprocess.run(command,cwd=scratch,stdout=log,stderr=log)
        if completed.returncode:
            raise RuntimeError((scratch/"run.log").read_text()[-1800:])
        table=scratch/"dabg.summary.txt"
        record=examine(table,mask,desired)
        if record["sample_column"].split(".")[0]!=sample or record["universe_n"]!={"all_main":1400703,"unique_known_clusters":593729}:
            raise ValueError("Unexpected vendor sample identity or incomplete FDR universe")
        record["cel_gzip_sha256"]=hashlib.sha256(compressed).hexdigest()
        table_dir=work/"native-tables"
        table_dir.mkdir(exist_ok=True)
        with table.open("rb") as src,gzip.open(table_dir/(sample+".summary.txt.gz"),"wb",compresslevel=1) as dst:
            shutil.copyfileobj(src,dst)
        return record


def verify_sample_sources(work, samples, records):
    with tarfile.open(work/"GSE24391_RAW.tar") as archive:
        for sample, record in zip(samples, records):
            with archive.extractfile(sample+".CEL.gz") as cel:
                cel_digest = hashlib.sha256(cel.read()).hexdigest()
            native = hashlib.sha256()
            with gzip.open(work/"native-tables"/(sample+".summary.txt.gz"), "rb") as table:
                for chunk in iter(lambda: table.read(1 << 20), b""):
                    native.update(chunk)
            if cel_digest != record["cel_gzip_sha256"] or native.hexdigest() != record["vendor_table_sha256"]:
                raise ValueError("Original CEL or native DABG table differs for "+sample)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["prepare","examine","vendor","summarize"])
    cli.add_argument("work",type=Path)
    cli.add_argument("--sources",type=Path,required=True)
    cli.add_argument("--table",type=Path)
    cli.add_argument("--sample")
    args=cli.parse_args()
    if args.action=="prepare":
        pgf=args.work/PGF
        if checksum(pgf)!=PGF_SHA:
            raise ValueError("Wrong PGF")
        with gzip.open(pgf,"rt") as src,(args.work/"anti-genomic.bgp").open("w") as dest:
            if background_design(src,dest)!=(45,16943):
                raise ValueError("Unexpected negative-control design")
        print(platform_universes(args.sources,args.work/"fdr-universes.bin"))
        return
    prior=json.loads(gzip.decompress((ROOT/"results/zeisel_precursor_curves.json.gz").read_bytes()))
    sets={g:list(row["intronic_probes"]) for g,row in prior["genes"].items()}
    desired={p for probes in sets.values() for p in probes}
    samples,_,_,_=sample_groups("GSE24391")
    if args.action in ("examine","vendor"):
        if args.sample not in samples:
            cli.error("Supply a registered --sample")
        mask=(args.work/"fdr-universes.bin").read_bytes()
        if args.action=="vendor":
            record=vendor_record(args.work.resolve(),args.sample,mask,desired)
        else:
            if args.table is None:
                cli.error("Supply the native --table")
            record=examine(args.table,mask,desired)
            if record["sample_column"].split(".")[0]!=args.sample:
                raise ValueError("Vendor table sample does not match the CEL")
            record["cel_gzip_sha256"]=checksum(args.work/(args.sample+".CEL.gz"))
        (args.work/(args.sample+".probabilities.json.gz")).write_bytes(
            gzip.compress(json.dumps(record,sort_keys=True,allow_nan=False).encode(),mtime=0))
        print(args.sample,record["universe_n"],record["bh_5pct"],len(record["p"]))
        return
    if checksum(args.work/"GSE24391_RAW.tar")!=RAW_SHA:
        raise ValueError("Raw CEL archive differs from registered source")
    records=[json.loads(gzip.decompress((args.work/(s+".probabilities.json.gz")).read_bytes())) for s in samples]
    verify_sample_sources(args.work, samples, records)
    design = {
        PGF: PGF_SHA,
        "HuEx-1_0-st-v2.r2.pgf": "bcc88c5fe58677c658ad0165c70eb135c7c1fa657d7a429aac8440a6c8565222",
        "HuEx-1_0-st-v2.r2.clf.gz": "3dc180554838ff4eef43ef6ee885a6394b21e6ed4d8104671ae9b7b81d29c5b8",
        "HuEx-1_0-st-v2.r2.clf": "f96e08a164c3f1b2092cc57a90063799719a03a4d4b7ed6b437020c6404b54ba",
        "anti-genomic.bgp": "680ed4e930b1f547917c24c936daceed4aa0f3f1021d4788c7fa3ec2c4ec5d2b",
        "fdr-universes.bin": "2d035b5b656b76e0cce0faa46af54dfa4dcd92eb95d67f5eca4c0628b6db3e95",
    }
    for filename, digest in design.items():
        if checksum(args.work/filename) != digest:
            raise ValueError("DABG input identity differs: "+filename)
    matrix=args.sources/"GSE24391_series_matrix.txt.gz"
    if checksum(matrix)!=CONFIG["GSE24391"][4]:
        raise ValueError("Wrong normalized signal matrix")
    signals=matrix_signals(matrix.read_bytes(),"GSE24391",desired)
    probabilities={p:[r["p"].get(p) for r in records] for p in desired}
    output={}
    for label in ("all_main","unique_known_clusters"):
        limits=[r["bh_5pct"][label] for r in records]
        genes={g:endpoint_evidence(probes,signals,probabilities,limits,prior["minutes"]) for g,probes in sets.items()}
        covered=[g for g,row in genes.items() if all(v is not None for v in row["median_log2"])]
        output[label]=dict(bh_5pct_by_sample=limits,genes=genes,complete=covered,
                           double_miss_complete=[g for g in MISSES if g in covered])
    report=dict(series="GSE24391",status="development measurement sensitivity",samples=samples,minutes=prior["minutes"],
                source_qc={s:{k:v for k,v in row.items() if k!="p"} for s,row in zip(samples,records)},variants=output,
                design_sha256=design,
                raw_tar_sha256=checksum(args.work/"GSE24391_RAW.tar"),bgp_sha256=checksum(args.work/"anti-genomic.bgp"),apt_sha256=checksum(args.work/"apt-probeset-summarize"))
    (ROOT/"results/zeisel_dabg_development.json.gz").write_bytes(
        gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0))
    print({k:(len(v["complete"]),len(v["double_miss_complete"])) for k,v in output.items()})


if __name__=="__main__":
    main()
