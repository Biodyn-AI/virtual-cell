"""Compare registered growth-factor, protein-production and loss markers in matched human cultures."""
import argparse
import csv
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd

from gross_rppa_treatment_composition import FILES
from score_flat90_transfer import RESULTS, require, save, sha
from score_myc_regulator_abundance import PANEL

SITES = {
    "MAPK_pT202_Y204":"p44-42-MAPK", "MEK1_pS217_S221":"MEK1", "Akt_pS473":"Akt", "Akt_pT308":"Akt",
    "GSK-3a-b_pS21_S9":"GSK-3a-b", "p70-S6K_pT389":"p70-S6K1", "S6_pS235_S236":"S6",
    "S6_pS240_S244":"S6", "4E-BP1_pS65":"4E-BP1", "eIF4E_pS209":"eIF4E", "mTOR_pS2448":"mTOR",
    "Rb_pS807_S811":"Rb",
}
TOTAL = ["Smad1", "Smad3", "Smad4", "PAI-1", "c-Myc", "E2F1", "Cyclin-E1", "Rb", "b-Actin"]
COFACTORS = ["SMAD2", "SMAD3", "SMAD4", "E2F4", "E2F5", "RBL1", "CEBPB", "SERPINE1",
             "MAPK1", "MAPK3", "MAP2K1", "ACTB", "GAPDH"]


def paired_log2(treated, reference):
    samples = np.asarray(treated) - np.asarray(reference)
    require(samples.shape == (3,) and np.isfinite(samples).all(), "Three physical complete specimens required")
    return dict(paired_log2=samples.tolist(), mean_log2=samples.mean(), geometric_mean_fold=2**samples.mean())


def score(gross, directory):
    matrix, metadata = [gross / f for f in ("gross_7.xlsx", "gross_25.xlsx")]
    annotation, tmt, other = [directory / f for f in ("annotation.csv", "abundance_gene_None.tsv", "mmc3.csv")]
    require(sha(matrix) == FILES[matrix.name] and sha(metadata) == FILES[metadata.name] and
            sha(annotation) == "8246fb3191b93d8604eb41cbd04e8dfd0c0bf3ac1a19f40fb52f5375dd508589" and
            sha(tmt) == "f3797927b6f43e85aa9a1e00c503bd7377f514c13c6a1a1e874786e6ffe80ffb" and
            sha(other) == "2f7026a5b6f5871c9411135d726e29d7bab43e8b191da9f9a894c1fd15f511e5", "Source identity mismatch")
    columns = pd.read_excel(metadata, sheet_name="MDD_sample_annotations", keep_default_na=False)
    levels = pd.read_excel(matrix, sheet_name="MDD_RPPA_Level3").set_index("antibody")
    with annotation.open() as stream:
        reagents = {r["MDD_style"].replace(chr(92), ""):r for r in csv.DictReader(stream)}
    labels = sorted(set(TOTAL) | set(SITES) | set(SITES.values()))
    require(set(labels) <= set(levels.index) and set(labels) <= set(reagents), "Registered RPPA reagent missing")
    assays = {}
    for hour in (1,4,8,24,48):
        values, samples = {}, {}
        for ligand in ("EGF","TGFB","PBS"):
            chosen = columns[(columns.collection == "C1") & columns.RPPA_QCpass.eq(True) &
                             (columns.ligand == ligand) & (columns.experimentalTimePoint == hour)].sort_values("replicate")
            require(list(chosen.replicate) == list("ABC") and
                    chosen.secondLigand.eq("EGF" if ligand == "TGFB" else "none").all(), "Wrong specimen pairing")
            samples[ligand] = list(chosen.specimenID)
            values[ligand] = {s:levels.loc[s,samples[ligand]].to_numpy(float) for s in labels}
        comparisons = {}
        for name, reference in (("TGFB", "EGF"), ("EGF", "PBS"), ("TGFB", "PBS")):
            antibodies = {s:paired_log2(values[name][s],values[reference][s]) for s in labels}
            normalized = {s:paired_log2(values[name][s]-values[name][total], values[reference][s]-values[reference][total])
                          for s,total in SITES.items()}
            comparisons[name+"_vs_"+reference] = dict(antibodies=antibodies, site_per_total_reagent=normalized)
        assays[hour] = dict(specimens=samples, comparisons=comparisons)
    subset = sorted(set(PANEL) | set(COFACTORS))
    tmt_rows = {g:[] for g in subset}
    with tmt.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["Index"] in tmt_rows:
                tmt_rows[row["Index"]].append(row)
    tmt_totals = {}
    for gene, matches in tmt_rows.items():
        record = dict(gene_rows=len(matches), eligible=False)
        if len(matches) == 1:
            row = matches[0]
            support = int(float(row["NumberPSM"]))
            record.update(protein_id=row["ProteinID"], PSM=support)
            if support >= 3 and ";" not in row["ProteinID"]:
                record.update(eligible=True, log2={})
                for h in (1,24):
                    values = {a:log2(float(row[f"{a}_{h}hr"])) for a in ("egf_tgf","egf","tgf","pbs")}
                    record["log2"][h] = {a+"_vs_"+b:values[a]-values[b] for a,b in
                                         (("egf_tgf","egf"),("egf","pbs"),("tgf","pbs"),("egf_tgf","pbs"))}
        tmt_totals[gene] = record
    with other.open() as stream:
        reader = csv.DictReader(stream)
        samples = [r["Sample_description"] for r in reader]
    return dict(Gross=assays, McLean_TMT=tmt_totals, site_total_labels=SITES,
                reagents={s:reagents[s] for s in labels}, Gross_SMAD_antibodies=[s for s in levels.index if "smad" in str(s).lower()],
                McLean_RPPA_new_TGF_samples=[s for s in samples if not s.startswith("A_") and "TGF" in s.upper()],
                McLean_RPPA_archival_TGF_samples=[s for s in samples if s.startswith("A_") and "TGF" in s.upper()],
                sources={p.name:sha(p) for p in (matrix, metadata, annotation, tmt, other)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gross", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    save(RESULTS / "tgfb_myc_matched_signaling_markers.json.gz", score(args.gross,args.directory))
