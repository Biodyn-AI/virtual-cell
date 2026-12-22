"""Check exact transcript coverage for both published Yerbes FLIP-L PCR assays."""
import argparse
import gzip
from itertools import groupby
from pathlib import Path
from statistics import mean

from quantify_myc_sra_subsamples import REFERENCE
from review_myc_flip_long import GENE, checked
from score_flat90_transfer import read_json, require, save, sha

ASSAYS = {"FLIP_L_1":("AGTGCCTCTCCCAGAAACTGA","GCTGTTCCAATCATACATGTAGCCATT","CAAGAAAGAAAACGCCCACTCC"),
          "FLIP_L_2":("GGCTCCCCCTGCATCAC","TTTGGCTTCCCTGCTAGATAAGG","CAGGAGGATGTTCATGGGAGATTCATGC")}
COMPLEMENT = str.maketrans("ACGT","TGCA")


def reverse(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


def spans(sequence, forward, reverse_primer, probe):
    # Reversing the assay covers the reverse strand without copying the whole reference sequence.
    lengths = set()
    for first,last in [(forward,reverse(reverse_primer)),(reverse_primer,reverse(forward))]:
        start = sequence.find(first)
        while start >= 0:
            low = start+len(first)
            end = sequence.find(last,low)
            while end >= 0:
                if probe in sequence[low:end] or reverse(probe) in sequence[low:end]:
                    lengths.add(end+len(last)-start)
                end = sequence.find(last,end+1)
            start = sequence.find(first,start+1)
    return sorted(lengths)


def run(transcriptome, primary, article):
    original = checked(article,"de8488f10f8bfbf4a97600f2d677a224d810dc6658af5e2755f5be6e6c1c5865").read_text()
    require(all(oligo in original for primers in ASSAYS.values() for oligo in primers),"Published oligos changed")
    source = read_json(primary)
    hits = {name:{} for name in ASSAYS}
    with gzip.open(checked(transcriptome,REFERENCE),"rt") as stream:
        for header,rows in groupby(stream,lambda r:r.startswith(">")):
            if header:
                ids = next(rows).strip().lstrip(">").split("|")
            else:
                seq = "".join(r.strip() for r in rows)
                for name,primers in ASSAYS.items():
                    lengths = spans(seq,*primers)
                    if lengths:
                        hits[name][ids[0]] = dict(gene=ids[1],symbol=ids[5],amplicon_lengths=lengths)
    by_assay = {}
    for name, members in hits.items():
        require(members and all(r["gene"]==GENE for r in members.values()),"Missing or off-target assay")
        require(all(members.keys() <= s["transcripts"].keys() for s in source["libraries"].values()),"Unquantified assay transcript")
        estimates = {g:sum(s["transcripts"][tx]["tpm"] for tx in members) for g,s in source["libraries"].items()}
        studies = {}
        def pair_summary(pairs,offset):
            p,e = [mean(estimates[g] for g in group) for group in zip(*pairs)]
            return dict(PBS_TPM=p,EGF_TPM=e,fold=e/p if p else None,centered_fold=e/p/offset if p else None)
        for study,row in source["studies"].items():
            pairs = row["PBS_EGF_pairs"]
            studies[study] = dict(means=pair_summary(pairs,row["means"]["reference_fold"]),
                pairs=[pair_summary([pair],ref["reference_fold"]) for pair,ref in zip(pairs,row["paired"],strict=True)])
        by_assay[name] = dict(members=members,over_250_bp=[t for t,r in members.items() if max(r["amplicon_lengths"])>250],
                              library_tpm=estimates,studies=studies)
    return dict(assays=by_assay, sources=dict(transcriptome=sha(transcriptome),primary=sha(primary),article_HTML=sha(article)),
                reviewer_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("transcriptome","primary","article","output"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    save(args.output,run(args.transcriptome,args.primary,args.article))
