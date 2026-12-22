"""Estimate bounded early EGF synthesis rates with complete experimental laboratories held out."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from forecast_osm_stat3_rna import FORECAST
from score_egf_convergence import panel_score
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

PERIODS = [(0,60),(60,180),(180,480)]
STUDIES = {"Zeisel":("GSE24391","Weizmann"), "Amit":("GSE6784","Weizmann"),
           "Lauriola":("GSE53405","Weizmann"), "Kiselev":("GSE69822","Babraham"),
           "Wolfer":("GSE14987","Wolfer"), "Bossel":("GSE33538","Weizmann")}


def kernel(half, times):
    """Fraction of current stock contributed by a unit production increment within each interval."""
    minutes = np.asarray(times)
    require(half>0 and (minutes>=0).all() and (minutes<=480).all(),"Unregistered time or half-life")
    return np.column_stack([(1-np.exp2(-np.clip(minutes-start,0,end-start)/half)) *
                            np.exp2(-np.maximum(0,minutes-end)/half) for start,end in PERIODS])


def donor_points(cohorts, held_lab, gene):
    grouped = defaultdict(list)
    for cohort in cohorts.values():
        if cohort["lab"] != held_lab and gene in cohort["observed"]:
            grouped[cohort["lab"]].append((cohort["times"], cohort["observed"][gene]))
    times, measurements, weights = [], [], []
    for studies in grouped.values():
        for clocks, observed in studies:
            times.extend(clocks)
            measurements.extend(observed)
            weights.extend([1/(len(grouped)*len(studies)*len(clocks))]*len(clocks))
    return times,measurements,weights


def fit(half,times,observed,weights,penalty):
    if not len(times):
        return np.ones(3)
    basis = kernel(half, times)
    ends = kernel(half,[60,180,480])
    weight = np.sqrt(weights)
    strength = np.sqrt(penalty/len(ends))
    def residual(synthesis):
        predicted = np.log2(1 + basis@(synthesis-1))
        constrained = np.log2(1 + ends@(synthesis-1))
        return np.r_[weight*(predicted-observed), strength*constrained]
    def gradient(synthesis):
        donor_stock = 1 + basis@(synthesis-1)
        landmark_stock = 1 + ends@(synthesis-1)
        return np.vstack((basis*(weight/donor_stock)[:,None], ends*(strength/landmark_stock)[:,None]))/np.log(2)
    sol = least_squares(residual, np.ones(3), jac=gradient, bounds=(.05,9.))
    require(sol.success, "Positive RNA production fit did not converge")
    return sol.x


def assemble():
    hashes = {}
    def load(filename):
        path = RESULTS/filename
        hashes[filename] = sha(path)
        return read_json(path)
    independent = load("pol2_transient_historical_transfer.json.gz")
    cohorts = {}
    for name,(accession,lab) in STUDIES.items():
        stem = "flat90_" + accession.lower()
        if name in ("Wolfer","Bossel"):
            assay = load(stem + "_protocol_score.json.gz")
            allowed = set(assay["central"]["summaries"]["resolved"]["genes"])
            values = {g:r for g,r in assay["observed_log2"].items() if g in allowed}
            predictions = independent[accession]["predicted_log2"]
        else:
            assay = load(stem + "_score.json.gz")
            values = {g:r["observed_log2"] for g,r in assay["genes"].items() if "observed_log2" in r}
            reference = load(stem + "_refinement.json.gz")
            predictions = {g:np.log2(row["rna_fold"]).tolist() for g,row in reference["models"]["flat90_transient"].items()}
        clocks = [i for i,t in enumerate(assay["minutes"]) if 0<t<=480]
        observations = {g:[v[i] for i in clocks] for g,v in values.items() if g in predictions and v and
                        max(clocks)<len(v) and all(v[i] is not None for i in clocks)}
        cohorts[name] = dict(lab=lab,times=[assay["minutes"][i] for i in clocks],observed=observations,
                             native={g:[predictions[g][i] for i in clocks] for g in observations})
    carrera = load("pol2_transient_carrera_transfer.json.gz")["genes"]
    cohorts["Carrera"] = dict(lab="Manchester", times=[30,90,180], observed={g:v["observed"][1:] for g,v in carrera.items()},
                              native={g:v["predicted"][1:] for g,v in carrera.items()})
    limt = load("limt_egf_published_transfer.json.gz")["scores"]["primary"]["genes"]
    cohorts["LIMT"] = dict(lab="Weizmann",times=[20,40,60,120,240,480], observed={g:v["observed"] for g,v in limt.items()},
                           native={g:v["predicted"]["native"] for g,v in limt.items()})
    return cohorts,hashes


def run():
    cohorts, records = assemble()
    roster = read_json(FORECAST)
    studies = {}
    coefficients = {}
    for lab in sorted({v["lab"] for v in cohorts.values()}):
        laws = {}
        for gene,row in roster["genes"].items():
            points = donor_points(cohorts,lab,gene)
            laws[gene] = {str(penalty):fit(row["half_minutes"],*points,penalty).tolist() for penalty in (.1,.5,1.)}
        coefficients[lab] = laws
        for name, cohort in cohorts.items():
            if cohort["lab"] != lab:
                continue
            predictions = defaultdict(dict)
            observed = {g:v for g,v in cohort["observed"].items() if g in laws}
            for gene in observed:
                basis = kernel(roster["genes"][gene]["half_minutes"],cohort["times"])
                native = np.asarray(cohort["native"][gene])
                predictions["native"][gene] = native.tolist()
                for penalty,synthesis in laws[gene].items():
                    amount = 1 + basis@(np.asarray(synthesis)-1)
                    predictions["kinetic_"+penalty][gene] = np.log2(amount).tolist()
                    predictions["mixture_"+penalty][gene] = np.log2(.5*(np.exp2(native)+amount)).tolist()
            studies[name] = dict(lab=lab,minutes=cohort["times"],**panel_score(observed,predictions,roster["historical"]))
    labs = {}
    for lab in coefficients:
        members = [v for v in studies.values() if v["lab"] == lab]
        labs[lab] = {panel: {arm:float(np.mean([v["panels"][panel]["mae"][arm] for v in members]))
                             for arm in members[0]["panels"][panel]["mae"]} for panel in ("all","historical")}
    return dict(studies=studies,labs=labs,coefficients=coefficients,input_sha256=records,roster_sha256=sha(FORECAST),
                plan_sha256=sha(ROOT/"docs/EGF_LAB_HELD_RNA_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(RESULTS/"egf_lab_held_early_rna.json.gz",run())
