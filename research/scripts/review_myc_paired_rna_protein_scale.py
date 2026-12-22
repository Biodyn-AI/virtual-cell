"""Compare late EGF/PBS MYC protein per RNA on the same reference genes in both studies."""
import argparse
from collections import defaultdict
import csv
import gzip
from itertools import product
from math import exp2, isclose, isfinite, log2
from pathlib import Path
from statistics import mean, median
from urllib.parse import urlsplit

import pandas as pd

from score_dusp6_gse282654 import HEADER, SAMPLES
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import geo_design


def residual(protein, rna, refs):
    require(refs and len(set(refs)) == len(refs) and "MYC" not in refs, "Invalid panel")
    pm, rm = median(protein[g] for g in refs), median(rna[g] for g in refs)
    p, r = protein["MYC"], rna["MYC"]
    require(all(isfinite(v) for v in (p, r, pm, rm)), "Invalid assay contrast")
    return dict(protein_fold=exp2(p), RNA_fold=exp2(r), protein_reference_fold=exp2(pm),
                RNA_reference_fold=exp2(rm), centered_protein_fold=exp2(p-pm),
                centered_RNA_fold=exp2(r-rm), raw_P_over_R=exp2(p-r),
                centered_P_over_R=exp2((p-pm)-(r-rm)))


def rna_contrast(samples, pbs, egf, genes):
    require(pbs and egf and not set(pbs) & set(egf), "Invalid cultures")
    return {g: log2(mean(samples[s][g] for s in egf)/mean(samples[s][g] for s in pbs)) for g in genes}


def read_gross(directory, metadata, genes, coding, hashes):
    design = geo_design(directory/"gross-metadata.gz")
    title = dict(zip(design["!Sample_geo_accession"][0], design["!Sample_title"][0], strict=True))
    ids, tpm, counts, names = defaultdict(set), {}, {}, {}
    for gsm, sample in metadata.items():
        if sample["hour"] != 24:
            continue
        path = directory/Path(urlsplit(sample["url"]).path).name
        hashes[path.name] = sha(path)
        require(hashes[path.name] == sample["sha256"], "Gross RNA archive changed")
        label = title["GSM"+gsm]
        arm, hour, preparation, rep, assay = label.split("_")
        require((arm, hour, preparation, assay) == (sample["group"], "24", "C1", "RNAseq"), "Wrong Gross culture")
        names[arm+rep] = gsm
        levels, fragments, seen = defaultdict(float), defaultdict(float), set()
        with gzip.open(path, "rt") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                tx, ens, _, _, _, symbol, *_ = row["target_id"].split("|")
                if symbol not in genes:
                    continue
                require(tx not in seen, "Duplicate transcript")
                seen.add(tx)
                ids[symbol].add(ens.split(".")[0])
                levels[symbol] += float(row["tpm"])
                fragments[symbol] += float(row["est_counts"])
                if tx in coding:
                    require(symbol == "MYC", "Coding transcript symbol mismatch")
                    levels["MYC_coding"] += float(row["tpm"])
        require(coding <= seen and isclose(levels["MYC"],sample["total_TPM"]), "Missing original MYC transcripts")
        tpm[gsm], counts[gsm] = levels, fragments
    require(len(names) == 7 and set(names) == {"PBSA","PBSB","PBSC","EGFA","EGFB","EGFC","EGFD"}, "Wrong Gross arms")
    return ids, tpm, counts, names


def read_mclean(path, genes, size_factors):
    ids, levels, counts = defaultdict(list), defaultdict(dict), defaultdict(dict)
    with gzip.open(path, "rt") as stream:
        records = csv.DictReader(stream)
        require(records.fieldnames == HEADER, "McLean library columns changed")
        for row in records:
            g = row["hgnc_symbol"]
            if g not in genes:
                continue
            ids[g].append(row["ensembl_gene_id"])
            for s in SAMPLES:
                count = int(row[s["column"]])
                levels[s["GSM"]][g] = count / size_factors[s["column"]]
                counts[s["GSM"]][g] = count
    return ids, levels, counts


def geometric(rows):
    # Each Gross RPPA pair is a biological collection from separate assay plates.
    return {field: exp2(mean(log2(row[field]) for row in rows)) for field in rows[0]}


def run(directory, workbook, kallisto_directory):
    dependencies = {k: RESULTS/v for k,v in dict(panel="myc_matched_channel_scale.json.gz",
        mapping="myc_cross_study_platforms.json", rppa="tgfb_myc_matched_signaling_markers.json.gz",
        gross="myc_late_rna_evaluation.json", counts="gse282654_dusp6_score.json",
        peptide="myc_v24_native_complete_peptide_encoding.json.gz", complete="myc_mclean_v24_native_complete.json.gz",
        design="osm_stat3_rna_forecast.json.gz").items()}
    base = {k:read_json(path) for k,path in dependencies.items()}
    hashes = {p.name:sha(p) for p in dependencies.values()}
    sources = [directory/"abundance_gene_None.tsv", workbook, directory/"mclean-counts.csv.gz"]
    for path, expected in zip(sources, (base["panel"]["sources"]["abundance_gene_None.tsv"],
            base["panel"]["sources"]["gross_7.xlsx"], base["counts"]["input_compressed_sha256"]), strict=True):
        hashes[path.name] = sha(path)
        require(hashes[path.name] == expected, "Changed source "+path.name)
    hashes["gross-metadata.gz"] = sha(directory/"gross-metadata.gz")
    require(hashes["gross-metadata.gz"]==base["design"]["metadata_sha256"], "Changed Gross collection identities")
    candidates = base["panel"]["shared_reference_symbols"]
    genes = sorted(["MYC", *candidates])
    require(len(candidates) == 115 and len(set(genes)) == 116, "Incorrect common assay panel")
    peptide_ids = list(base["peptide"]["encoding_transcripts"].values())
    coding = set(peptide_ids[0])
    require(len(coding)==4 and len(peptide_ids)==9 and all(set(v)==coding for v in peptide_ids), "Changed peptide identity")
    qids, gross_rna, gross_depth, names = read_gross(directory, base["gross"]["samples"], genes, coding, hashes)
    mids, mclean_rna, mclean_depth = read_mclean(sources[2], genes, base["counts"]["size_factors"])
    checks = {}
    with sources[0].open() as stream:
        tmt_rows = {r["Index"]:r for r in csv.DictReader(stream,delimiter="\t") if r["Index"] in genes}
    tmt = {g: log2(float(r["egf_24hr"])/float(r["pbs_24hr"])) for g,r in tmt_rows.items()}
    antibody = {g:v["antibody"] for g,v in base["mapping"]["shared_antibodies"].items()} | {"MYC":"c-Myc"}
    specimens = base["rppa"]["Gross"]["24"]["specimens"]
    grid = pd.read_excel(workbook, sheet_name="MDD_RPPA_Level3").set_index("antibody")
    protein = {c: {g:float(grid.at[antibody[g],egf]-grid.at[antibody[g],pbs]) for g in genes}
               for c,egf,pbs in zip("ABC", specimens["EGF"], specimens["PBS"],strict=True)}
    # Only registered cultures A/B/C establish the expression floors. Culture D is a separate sensitivity check.
    g_groups = [[names[a+c] for c in "ABC"] for a in ("PBS","EGF")]
    m_groups = [[s["GSM"] for s in SAMPLES if s["group"]==a] for a in ("PBS","EGF")]
    for g in genes:
        checks[g] = dict(same_gene=len(mids[g])==1 and set(mids[g])==qids[g], gross_ids=sorted(qids[g]),
            mclean_ids=mids[g], min_Gross_TPM=min(gross_rna[s].get(g,0) for v in g_groups for s in v),
            min_Gross_fragments=min(gross_depth[s].get(g,0) for v in g_groups for s in v),
            min_McLean_counts=min(mclean_depth[s].get(g,0) for v in m_groups for s in v), PSM=int(tmt_rows[g]["NumberPSM"]))
    panels = {}
    for name,tf,cf,psm in (("primary",1,20,3),("positive",0,0,3),("high_TPM_PSM",5,50,10)):
        panels[name] = [g for g in candidates if (c:=checks[g])["same_gene"] and c["min_Gross_TPM"]>0
            and c["min_Gross_TPM"]>=tf and c["min_Gross_fragments"]>=cf and c["min_McLean_counts"]>0
            and c["min_McLean_counts"]>=cf and c["PSM"]>=psm]
    require(checks["MYC"]["same_gene"] and len(panels["primary"])>=50, "Unresolved RNA identity or insufficient panel")
    used = sorted(set(sum(panels.values(),[])) | {"MYC"})
    # Applying the coding fraction from the same physical library retains the original count-library scale.
    for s, r in base["complete"]["samples"].items():
        four = sum(r["MYC_tpm"][t] for t in sorted(coding))
        mclean_rna[s]["MYC_coding"] = mclean_rna[s]["MYC"] * four / r["gene_summed_TPM"]
    def estimates(refs, gross_groups=g_groups, mclean_groups=m_groups, gross_blocks="ABC", target="MYC"):
        gr = rna_contrast(gross_rna, *gross_groups, [*refs,target])
        mr = rna_contrast(mclean_rna, *mclean_groups, [*refs,target])
        gr["MYC"], mr["MYC"] = gr[target], mr[target]
        gs = geometric([residual(protein[c],gr,refs) for c in gross_blocks])
        ms = residual(tmt,mr,refs)
        return dict(Gross=gs,McLean=ms,raw_D=gs["raw_P_over_R"]/ms["raw_P_over_R"],
                    centered_D=gs["centered_P_over_R"]/ms["centered_P_over_R"])
    profiles = {}
    for name, refs in panels.items():
        profiles[name] = {t:estimates(refs,target=t) for t in ("MYC","MYC_coding")}
    refs = panels["primary"]
    clean = base["gross"]["groups"]["primary"][0]
    historic = estimates(refs,[[str(s) for s in clean[a]] for a in ("PBS","EGF")])
    one_ref = {g:estimates([a for a in refs if a!=g])["centered_D"] for g in refs}
    per_culture = {}
    omissions = {}
    for i,c in enumerate("ABC"):
        trim = lambda groups: [[s for j,s in enumerate(v) if j!=i] for v in groups]
        # McLean's sole protein value is held fixed. Each labelled RNA/protein index is a collection, not a shared well.
        single_g = [[v[i]] for v in g_groups]
        single_m = [[v[i]] for v in m_groups]
        per_culture[c] = estimates(refs,single_g,single_m,c)
        for j,k in product(range(3),repeat=2):
            reduced_m = [[s for n,s in enumerate(v) if n!=omit] for v,omit in zip(m_groups,(j,k),strict=True)]
            omissions[f"{c}/PBS{j+1}/EGF{k+1}"] = estimates(refs,trim(g_groups),reduced_m,
                "".join(x for x in "ABC" if x!=c))["centered_D"]
    primary = profiles["primary"]["MYC"]
    centered_references = {}
    gr, mr = [rna_contrast(samples,*groups,refs) for samples,groups in ((gross_rna,g_groups),(mclean_rna,m_groups))]
    scale = primary["centered_D"] / primary["raw_D"]
    for g in refs:
        centered_references[g] = exp2(mean(protein[c][g] for c in "ABC")-gr[g]-tmt[g]+mr[g])*scale
    aligned = full_library_panel(kallisto_directory,base["complete"]["samples"], used, checks, coding,
                                 m_groups, refs, tmt, profiles["primary"], hashes)
    return dict(panels=panels, enrollment=checks, results=profiles, Gross_clean_filename_sensitivity=historic,
        Gross_collection_and_McLean_RNA_block=per_culture, omitted_one_Gross_pair_and_one_per_McLean_RNA_arm=omissions,
        omitted_one_reference=one_ref, reference_gene_centered_D=centered_references,
        references_with_D_at_or_below_MYC=sum(v<=primary["centered_D"] for v in centered_references.values()),
        full_native_reference=aligned, peptide_compatible_transcripts=sorted(coding), Gross_libraries=names,
        Gross_specimens=specimens, McLean_samples=SAMPLES, inputs_sha256=hashes, script_sha256=sha(Path(__file__)))


def full_library_panel(folder, receipts, genes, checks, coding, groups, refs, tmt, gross, hashes):
    quantities = {}
    identities = {ens:g for g in genes for ens in checks[g]["gross_ids"]}
    for gsm, record in receipts.items():
        path = folder/gsm/"abundance.tsv.gz"
        digest = sha(path)
        require(digest==record["abundance_gz_sha256"], "Full Kallisto input mismatch")
        hashes[gsm+"/abundance.tsv.gz"] = digest
        values = defaultdict(float)
        with gzip.open(path,"rt") as stream:
            for r in csv.DictReader(stream,delimiter="\t"):
                fields = r["target_id"].split("|")
                symbol = identities.get(fields[1].split(".")[0])
                if symbol:
                    require(fields[5]==symbol, "Inconsistent original transcript mapping")
                    values[symbol] += float(r["tpm"])
                    if fields[0] in coding:
                        values["MYC_coding"] += float(r["tpm"])
        require(isclose(values["MYC"],record["gene_summed_TPM"]) and
                isclose(values["MYC_coding"],sum(record["MYC_tpm"][t] for t in sorted(coding))),
                "Whole-library MYC total or peptide-coding sum did not replay")
        quantities[gsm] = values
    shared = [g for g in refs if all(v[g]>0 for v in quantities.values())]
    require(shared==refs, "Reference panel differs in native full-library assay")
    outcomes = {}
    for target in ("MYC","MYC_coding"):
        mr = rna_contrast(quantities,*groups,[*refs,target])
        mr["MYC"] = mr[target]
        ms = residual(tmt,mr,refs)
        gs = gross[target]["Gross"]
        outcomes[target] = dict(McLean=ms,Gross=gs,centered_D=gs["centered_P_over_R"]/ms["centered_P_over_R"],
                                raw_D=gs["raw_P_over_R"]/ms["raw_P_over_R"])
    return outcomes


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("workbook",type=Path)
    cli.add_argument("--full-kallisto",type=Path,required=True)
    args = cli.parse_args()
    save(RESULTS/"myc_paired_rna_protein_scale.json.gz",run(args.directory,args.workbook,args.full_kallisto))
