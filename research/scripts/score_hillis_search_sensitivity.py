"""Put the native MYC search in context with mass selection and comparably sampled proteins."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import log2
from pathlib import Path
import re

from extract_myc_raw_spectra import ISOTOPE, PROTON, RESIDUES
from score_hillis_native_myc import acquisition_headers, score_winners
from score_myc_raw_spectra import read_comet, protein_ids
from search_myc_raw_fraction import FROZEN, checksum

RESULTS=Path(__file__).resolve().parents[1]/"results"


def labeled_mass(sequence):
    return (18.010565+sum(RESIDUES[aa] for aa in sequence)+229.162932*(1+sequence.count("K"))
            +57.021464*sequence.count("C"))


def mass_matches(mz,charge,neutral):
    if charge<=0:
        return False
    delta=(mz-PROTON)*charge-neutral
    return any(abs(delta-i*ISOTOPE)<=neutral*20e-6 for i in (-1,0,1,2,3))


def detect(reference,records):
    per_protein=defaultdict(lambda:defaultdict(set))
    for plex,accession,sequence in records:
        if accession in reference and plex in "ABC":
            per_protein[accession][plex].add(sequence.replace("I","L"))
    return dict(reference_proteins=len(reference),at_least_one_peptide=len(per_protein),
                two_sequences_in_two_plexes=sum(sum(len(seq)>=2 for seq in v.values())>=2 for v in per_protein.values()))


def review(folder,project_results):
    data=json.loads((RESULTS/"myc_mclean_tmt_24h.json").read_bytes())
    if checksum(folder/"mclean-protein.tsv")!=data["files"]["protein"]["sha256"] or checksum(folder/"human.fasta")!=FROZEN["database"]:
        raise ValueError("Source proteome or reference database changed")
    sequences=[r["sequence"] for r in data["peptides"]]
    with gzip.open(project_results/"hillis_native_masked_sequence_receipt.json.gz","rt") as f:
        global_receipt=json.load(f)
    mass_counts={}
    all_winners={}
    for plex in "ABCD":
        hashes=global_receipt["searches"][plex]["file_sha256"]
        if any(checksum(folder/plex/k)!=hashes[k] for k in ("masked.mgf","masked.txt")):
            raise ValueError("Source search differs")
        headers=acquisition_headers(folder/plex/"masked.mgf")
        mass_counts[plex]={seq:sum(mass_matches(mz,z,labeled_mass(seq)) for _,_,mz,z in headers) for seq in sequences}
        all_winners.update({(plex,scan):r for scan,r in read_comet(folder/plex/"masked.txt").items()})
    judged,passing=score_winners(all_winners)
    if judged["MYC_winners"]!=global_receipt["MYC_winners"]:
        raise ValueError("Global assignment mismatch")
    with (folder/"human.fasta").open() as f:
        forward={row.split()[0][1:] for row in f if row.startswith(">sp|") and " OX=9606 " in row}
    records=[]
    for (plex,scan),seq in passing.items():
        hit=all_winners[plex,scan]
        ids=protein_ids(hit)
        if len(ids)==1 and next(iter(ids)) in forward and int(hit["protein_count"])==1 and re.fullmatch(r"[A-Z-]\."+seq+r"\.[A-Z-]",hit["modified_peptide"]):
            records.append((plex,next(iter(ids)).split("|")[1],seq))
    with (folder/"mclean-protein.tsv").open() as f:
        proteins=list(csv.DictReader(f,delimiter="\t"))
    human={i.split("|")[1] for i in forward}-{"P01106"}
    myc=float(data["protein"]["ReferenceIntensity"])
    groups={}
    for low,high in ((11,11),(8,14)):
        for intensity_gate in (False,True):
            ref={r["Index"] for r in proteins if r["Index"] in human and low<=int(r["NumberPSM"])<=high
                 and (not intensity_gate or (float(r["ReferenceIntensity"])>0 and abs(log2(float(r["ReferenceIntensity"])/myc))<=1))}
            groups[f"psm_{low}_{high}_intensity_{intensity_gate}"]=detect(ref,records)
    return dict(matched_source_proteins=groups,MYC_nine_unmodified_mass_window_scans=mass_counts,
                source_mclean_protein_sha256=data["files"]["protein"]["sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--results",type=Path,default=RESULTS)
    a=p.parse_args()
    report=review(a.source,a.results)
    (a.results/"hillis_native_search_sensitivity.json.gz").write_bytes(gzip.compress(json.dumps(report,sort_keys=True).encode(),mtime=0))
