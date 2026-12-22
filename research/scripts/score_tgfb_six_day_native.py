"""Seal six-day native and RNA-only forecasts and compare them with held cultures."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np

from forecast_tgfb_myc_repression import FIT
from forecast_tgfb_sustained_rna import FREEZE, step_fraction
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_tgfb_cross_lab import boston, geo_design
from score_tgfb_smad_rna import SEALED, normalize_counts
from score_tgfb_sustained_rna import HGNC, sequenced
from score_tgfb_transcription_occupancy import SOURCES, summarize_panel

FORECAST = RESULTS/"tgfb_six_day_native_forecasts.json.gz"
DAY6_COLUMNS = ("TGFB_KO_Day0_Replicate_1","TGFB_KO_Day0_Replicate_2","TGFB_KO_Day6_Replicate_1","TGFB_KO_Day6_Replicated_2")


def compare_grades(tight, standard):
    differences, meters, drift = [], [], []
    for arm in ("0","1"):
        left,right = (d["arms"][arm] for d in (tight,standard))
        for run in (left,right):
            audit = run["audit"]
            require(audit["reserve_crossing_minutes"] is None and audit["metabolic_minutes"] == tight["minutes"],
                    "Requested horizon exceeds physical funding")
            meters.extend(audit["max_meter_relative_error"].values())
            drift.extend(v["max_abs_drift_M"] for v in audit["conservation"].values())
        for group in ("metabolic_states","rna_nM","protein_nmol"):
            a,b = left[group],right[group]
            if isinstance(a,dict):
                require(a.keys() == b.keys(),"Changed species")
                a,b = [a[g] for g in sorted(a)], [b[g] for g in sorted(b)]
            else:
                a,b = np.transpose(a),np.transpose(b)
            a,b = np.asarray(a),np.asarray(b)
            require(np.isfinite([a,b]).all() and min(a.min(),b.min()) >= 0,"Invalid trajectory")
            differences.append(np.max(np.max(abs(a-b),axis=1)/np.maximum(1e-20,np.max(abs(a),axis=1))))
    checks = dict(max_grade_relative_discrepancy=max(differences),max_chain_discrepancy=max(meters),
                               max_pool_drift_M=max(drift),changed_births=len(tight["native_births"]))
    require(max(differences) < .002 and max(meters) < 5e-5 and max(drift) < 1e-9,"Failed solver replay")
    return checks


def freeze():
    original = read_json(SEALED)
    halves = {g:r["half_minutes"] for g,r in original["genes"].items()}
    halves["MYC"] = read_json(FIT)["variants"]["native"]["direct"]["half_minutes"]
    models, receipts, validation = {}, {}, {}
    for profile in ("full","weighted"):
        files = [RESULTS/f"tgfb_six_day_native_{profile}_{g}.json.gz" for g in ("tight","standard")]
        tight,standard = map(read_json,files)
        require(tight["sbml_sha256"] == standard["sbml_sha256"] and tight["donor_sha256"] == sha(FREEZE) and
                tight["native_gains"].keys() == halves.keys(), "Changed native models or donor")
        validation[profile] = compare_grades(tight,standard)
        clocks = tight["minutes"]
        models["native_"+profile] = tight["rna_log2"]
        positive = np.array(clocks[1:])
        models["reduced_"+profile] = {g:[0.,*np.log2(1+v*step_fraction(positive,halves[g])).tolist()]
                                      for g,v in tight["native_gains"].items()}
        receipts.update({p.name:sha(p) for p in files})
    return dict(minutes=clocks,models=models,validation=validation,run_sha256=receipts,
                donor_sha256=sha(FREEZE),plan_sha256=sha(RESULTS.parent/"docs/TGFB_SIX_DAY_NATIVE_PLAN.md"))


def day_six_columns(header):
    require(all(header.count(k)==1 for k in DAY6_COLUMNS),"Missing or repeated parental libraries")
    return [header.index(k) for k in DAY6_COLUMNS]


def day_six_counts(directory,ids):
    name,expected = SOURCES["GSE89152"]
    path = directory/name
    design = geo_design(directory/"GSE89152-design.gz")
    by_title = dict(zip(design["!Sample_title"][0],design["!Sample_geo_accession"][0],strict=True))
    gsms = [by_title[n.replace("TGFB_KO","TGFB_Induction").replace("Replicated","Replicate")] for n in DAY6_COLUMNS]
    require(sha(path) == expected and len(set(gsms)) == 4,"Changed sequence count file or identities")
    by_id = {v:k for k,v in ids.items()}
    positions,rows = {},[]
    with gzip.open(path,"rt") as f:
        reader = csv.reader(f,delimiter="\t")
        columns = day_six_columns(next(reader))
        for row in reader:
            g = row[0] if row[0] in ids else by_id.get(row[0].split(".")[0])
            if g is not None:
                require(g not in positions,"Ambiguous counted gene")
                positions[g] = len(rows)
            rows.append([int(row[i]) for i in columns])
    raw = np.array(rows)
    normalized,factors = normalize_counts(raw,"median_ratio")
    log = np.log2(normalized+.5)
    return {g:{8640:(log[i,2:]-log[i,:2]).tolist()} for g,i in positions.items() if raw[i,:2].min() >= 10},dict(
        source_sha256=sha(path),gsms=gsms,physical_columns=DAY6_COLUMNS,factors=factors.tolist(),table_rows=len(rows))


def score(directory,hgnc,expected):
    require(sha(FORECAST) == expected,"Changed sealed six-day predictions")
    frozen = read_json(FORECAST)
    donor = read_json(FREEZE)
    ids = donor["ids"]
    roster = {g:{"id":v} for g,v in ids.items()}
    clocks = [(d*1440,f"TGF_day_{d}") for d in (4,5,6)]
    arrays,receipt = boston(directory,hgnc,roster,tuple(clocks),HGNC)
    sources = {"Boston":(arrays,receipt),"GSE122093":sequenced(directory,"GSE122093",120,ids),
               "GSE89152":day_six_counts(directory,ids)}
    outcomes = {}
    for study,(measurements,source) in sources.items():
        dates = sorted(next(iter(measurements.values())).keys())
        outcomes[study] = {}
        for time in dates:
            index = frozen["minutes"].index(time)
            records = {g:dict(paired_log2=r[time],prediction={"constant":0.,**{
                name:genes[g][index] for name,genes in frozen["models"].items()}}) for g,r in measurements.items()}
            panels = {"all":sorted(set(records)-{"MYC"}),"historical":sorted(set(records)&set(donor["historical"])),"MYC":["MYC"]}
            outcomes[study][str(time//1440)] = dict(records=records,evidence=source,panels={
                label:summarize_panel(records,genes,"native_weighted") for label,genes in panels.items()})
    return dict(cohorts=outcomes,forecast_sha256=expected,reviewer_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="mode",required=True)
    cmd.add_parser("freeze")
    assessment = cmd.add_parser("score")
    assessment.add_argument("directory",type=Path)
    assessment.add_argument("hgnc",type=Path)
    assessment.add_argument("sealed_sha256")
    args = cli.parse_args()
    if args.mode == "freeze":
        save(FORECAST,freeze())
        print(sha(FORECAST))
    else:
        save(RESULTS/"tgfb_six_day_native_transfer.json.gz",score(args.directory,args.hgnc,args.sealed_sha256))
