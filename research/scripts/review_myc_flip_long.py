"""Test the reported EGF–MYC–FLIP-L branch in the two original MCF10A experiments."""
import argparse
import csv
import gzip
from itertools import groupby
from math import exp2, isclose, isfinite, log2
from pathlib import Path
from statistics import mean, median

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from review_myc_transcript_mixture import V24_SHA

GENE = "ENSG00000003402.19"
CANONICAL = "2686706dd388478af78291eabd23c60f425c2eea776f4bc0b1257d638b11dd84"
ENROLLED = "0275e24f092b3cb6a144aea339464c063f1be98387b1c04f860831f4188e6287"
PANEL = "0df4b908329a78b9ec7a42f94aa54acc70791a11355726209055c8a9330b18ac"
ASSAY = "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8"


def checked(path, expected):
    require(sha(path) == expected, "Changed source: " + str(path))
    return path


def translations(path):
    with gzip.open(checked(path, V24_SHA), "rt") as stream:
        for is_header, lines in groupby(stream, lambda line: line.startswith(">")):
            if is_header:
                ids = next(lines).strip().lstrip(">").split("|")
            else:
                yield ids, "".join(line.strip() for line in lines)


def peptide_matches(peptides, products, canonical):
    # Leucine and isoleucine have equal mass. Compare every sequence against
    # the full reference, even when the deposit assigned it to a single protein.
    queries = {pep:pep.replace("I","L") for pep in peptides}
    hits = {pep:dict(in_canonical=q in canonical.replace("I","L"), alternative_transcripts=[]) for pep,q in queries.items()}
    for transcript, chain in products:
        if chain != canonical:
            chain = chain.replace("I","L")
            for pep,q in queries.items():
                if q in chain:
                    hits[pep]["alternative_transcripts"].append(transcript)
    for hit in hits.values():
        hit["alternative_transcripts"].sort()
    return hits


def library(path, digest, long, panel):
    refs = dict.fromkeys(panel,0.)
    tx = {}
    with gzip.open(checked(path,digest),"rt") as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            ids = row["target_id"].split("|")
            if ids[5] in refs:
                refs[ids[5]] += float(row["tpm"])
            if ids[1] == GENE:
                require(ids[5] == "CFLAR" and ids[0] not in tx, "Wrong or repeated transcript")
                values = {"tpm":float(row["tpm"]), "fragments":float(row["est_counts"])}
                require(all(isfinite(v) and v >= 0 for v in values.values()), "Invalid transcript estimate")
                tx[ids[0]] = values
    require(set(long) <= tx.keys() and min(refs.values())>0, "Missing native transcript or panel")
    totals = {metric:{key:sum(tx[t][metric] for t in members) for key,members in
                      (("canonical",long),("total",tx))} for metric in ("tpm","fragments")}
    return dict(transcripts=tx,refs=refs,canonical_tpm_fraction=totals["tpm"]["canonical"]/totals["tpm"]["total"],**totals)


def contrast(pairs, samples):
    pbs, egf = zip(*pairs)
    refs = samples[pbs[0]]["refs"]
    offset = exp2(median(log2(mean(samples[g]["refs"][r] for g in egf)/
                               mean(samples[g]["refs"][r] for g in pbs)) for r in refs))
    out = {"reference_fold":offset}
    for label in ("canonical","total"):
        control,treat = [mean(samples[g]["tpm"][label] for g in group) for group in (pbs,egf)]
        fold = treat/control if control else None
        out[label] = dict(PBS_TPM=control, EGF_TPM=treat, fold=fold, centered_fold=fold/offset if fold is not None else None)
    return out


def reporters(row):
    readings = {f"{a}_{h}hr":float(row[f"{a}_{h}hr"]) if row[f"{a}_{h}hr"]!="NA" else None
                for a in ("pbs","egf") for h in (1,24)}
    folds = {}
    for h in (1,24):
        c,e = (readings[f"{a}_{h}hr"] for a in ("pbs","egf"))
        folds[h] = e/c if c and e is not None and e>0 else None
    return dict(intensities=readings,folds=folds)


def review_plex(paths, assay, translations_path, canonical):
    grouped = {}
    for kind in ("gene","protein"):
        with checked(paths[kind],assay["files"][kind]["sha256"]).open() as stream:
            rows = [r for r in csv.DictReader(stream,delimiter="\t") if
                    r.get("Gene",r["Index"])=="CFLAR" or "O15519" in r.get("ProteinID",r["Index"]).split(";")]
        grouped[kind] = [dict(index=r["Index"], other_id=r.get("ProteinID",r.get("Gene")),
                             PSM=int(r["NumberPSM"]), max_probability=float(r["MaxPepProb"]), **reporters(r)) for r in rows]
    canonical_il = canonical.replace("I","L")
    peptide_rows = []
    with checked(paths["peptides"],assay["files"]["peptides"]["sha256"]).open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            peptide = row["Peptide"]
            if (peptide.replace("I","L") in canonical_il or row["Gene"]=="CFLAR" or row["ProteinID"]=="O15519"):
                peptide_rows.append(row)
    hits = peptide_matches({r["Peptide"] for r in peptide_rows},
                           ((ids[1],seq) for ids,seq in translations(translations_path)),canonical)
    evidence, specific = [], {}
    for r in peptide_rows:
        pep = r["Peptide"]
        hit = hits[pep]
        quant = reporters(r)
        assigned = r["Gene"]=="CFLAR" and r["ProteinID"]=="O15519"
        passes = assigned and hit["in_canonical"] and not hit["alternative_transcripts"]
        if passes and quant["folds"][24] is not None:
            require(pep not in specific, "Duplicate FLIP-L peptide quantification")
            specific[pep] = quant["folds"][24]
        evidence.append(dict(sequence=pep, assigned_gene=r["Gene"], assigned_protein=r["ProteinID"],
                             max_probability=float(r["MaxPepProb"]),canonical_specific=passes, **hit, **quant))
    return dict(groups=grouped, peptide_rows=evidence, released_reporter_channels=assay["channels"],
                specific_late_folds=specific, specific_median_log2=median(map(log2,specific.values())) if specific else None)


def run(gross, mclean, translations_path, sources, plex_dir):
    enrollment = read_json(checked(sources/"isoform-enrollment.json", ENROLLED))
    canonical = "".join(checked(sources/"O15519.fasta", CANONICAL).read_text().splitlines()[1:])
    require(len(canonical)==480, "Unexpected canonical chain")
    found = [dict(protein=i[0],transcript=i[1],gene=i[2],symbol=i[6]) for i,s in translations(translations_path) if s==canonical]
    require(found==enrollment["matches"],"Native translation enrollment changed")
    long = sorted(i["transcript"] for i in found)
    previous_path, assay_path = RESULTS/"myc_paired_rna_protein_scale.json.gz", RESULTS/"myc_mclean_tmt_24h.json"
    previous, assay = read_json(checked(previous_path,PANEL)), read_json(checked(assay_path,ASSAY))
    panel = previous["panels"]["primary"]
    require(len(panel)==108 and "CFLAR" not in panel,"Invalid reference panel")
    libraries, studies = {}, {}
    hashes = {p.name:sha(p) for p in (translations_path,sources/"isoform-enrollment.json",sources/"O15519.fasta",previous_path, assay_path)}
    for study in ("Gross","McLean"):
        pairs = []
        for i,block in enumerate("ABC",1):
            pair = []
            for arm in ("PBS","EGF"):
                if study=="Gross":
                    gsm = "GSM"+previous["Gross_libraries"][arm+block]
                    key, = [k for k in previous["inputs_sha256"] if k.startswith(gsm+"_")]
                    path = gross/key
                else:
                    sample, = [s for s in previous["McLean_samples"] if s["group"]==arm and s["replicate"]==i]
                    gsm = sample["GSM"]
                    key = gsm+"/abundance.tsv.gz"
                    path = mclean/key
                hashes[key] = previous["inputs_sha256"][key]
                libraries[gsm] = library(path,hashes[key],long,panel)
                pair.append(gsm)
            pairs.append(pair)
        summary = contrast(pairs,libraries)
        expected = previous["full_native_reference"]["MYC_coding"][study]["RNA_reference_fold"]
        require(isclose(summary["reference_fold"],expected),"Mismatch with historical reference normalization")
        studies[study] = dict(PBS_EGF_pairs=pairs,means=summary,paired=[contrast([p],libraries) for p in pairs],
                              omit_one_pair=[contrast([p for i,p in enumerate(pairs) if i!=k],libraries) for k in range(3)],
                              supported_in_all_six={k:all(libraries[g]["tpm"][k]>=1 and libraries[g]["fragments"][k]>=20
                                                         for p in pairs for g in p) for k in ("total","canonical")})
    difference = {k:log2(studies["McLean"]["means"]["canonical"][k]/studies["Gross"]["means"]["canonical"][k])
                  for k in ("fold","centered_fold")}
    paths = {k:plex_dir/Path(assay["files"][k]["path"]).name for k in ("peptides","gene","protein")}
    plex = review_plex(paths,assay,translations_path,canonical)
    hashes.update({p.name:assay["files"][k]["sha256"] for k,p in paths.items()})
    return dict(enrollment=enrollment, sources=hashes, libraries={g:{k:v for k,v in s.items() if k!="refs"} for g,s in libraries.items()},
                studies=studies,McLean_minus_Gross_log2=difference,McLean_plex=plex,reviewer_sha256=sha(Path(__file__)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("gross","mclean","translations","sources","plex_dir","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    save(args.output, run(args.gross,args.mclean,args.translations,args.sources,args.plex_dir))
