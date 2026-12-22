"""Forecast and independently score an HGF receptor activation proxy in MCF10A."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys
from urllib.request import urlopen
import xml.etree.ElementTree as ET

from score_gross_rppa_erk import HOURS, MATRIX_SHA256, MATRIX_SIZE, MATRIX_URL

ROOT = Path(__file__).resolve().parents[1]
ROW = "P-Met_pY1234_Y1235"
OBS = "data/sparced/input_files/Observables.txt"
OBS_SHA = "1658d1e5ad80fe69caf08e67c4bad56e309dec69a3d50a64572d6b806da2c8b7"
ANCHOR_SHA = "2e79bba61802c41d6dd5fe6a1883674acedd1060ab72ed0eac266e42dcad4d44"
FORECAST = ROOT / "results/hgf_met_forecast.json"
ATOL = 1e-14


def checked(body, digest):
    if sha256(body).hexdigest() != digest:
        raise ValueError("Source checksum mismatch")
    return body


def met_species(locations, weights):
    names = sorted(n for n in locations if n.startswith("pHGF_Met"))
    if len(names) != 24 or any(locations[n] != "Cytoplasm" or weights.get(n) != 2 for n in names):
        raise ValueError("MET phosphodimer stoichiometry or compartment")
    return names


def contrasts(treated, vehicle):
    if len(treated) != 5 or len(vehicle) != 5 or not all(map(math.isfinite, (*treated, *vehicle))):
        raise ValueError("Five finite receptor concentrations per group required")
    def log_ratio(a, b):
        return math.log2(a/b) if min(a, b) > 0 else None
    return dict(paired=[log_ratio(a,b) for a,b in zip(treated, vehicle)],
                shape=[log_ratio(a,treated[0]) for a in treated[1:]])


def predict():
    import numpy as np
    import predict_dusp6_gse282654 as native
    sys.path.insert(0, str(ROOT / "src"))
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse
    parent = json.loads(checked((ROOT / "results/dusp6_hgf_forecast.json").read_bytes(), ANCHOR_SHA))
    source = checked((ROOT/native.SOURCE).read_bytes(), parent["source_sha256"]).decode()
    fit = json.loads(checked((ROOT / "results/dusp6_memory_candidate.json").read_bytes(), parent["fit_sha256"]))
    revised = build_feedback_sbml(source, Dusp6Memory(**fit["parameters"]))
    checked(revised.encode(), parent["variant_sha256"])
    matrix = checked((ROOT/OBS).read_bytes(), OBS_SHA).decode()
    rows = list(csv.DictReader(io.StringIO(matrix), delimiter="\t"))
    xml = ET.fromstring(source)
    locations = {s.get("id"):s.get("compartment") for s in xml.iterfind(".//{*}species")}
    volumes = {c.get("id"):float(c.get("size")) for c in xml.iterfind(".//{*}compartment")}
    selected = met_species(locations, {r[""]:float(r["Met"]) for r in rows})
    times = np.array([0,*HOURS])*3600.
    cases = {}
    state_errors = {}
    for group, dose in (("PBS",0.),("HGF",40/79.7)):
        ligands = {n:dose if n=="HGF" else 0. for n in LIGANDS}
        rhs = ConcentrationRHS(revised, ligands)
        native.verify_ligands(ligands, {n:float(rhs.initial_state[rhs.species.index(n)]) for n in LIGANDS},
                              {n:volumes[locations[n]] for n in LIGANDS})
        idx = [rhs.species.index(n) for n in selected]
        anchor = next(x for x in parent["reporter_trajectories"] if x["model"]=="feedback" and x["HGF_nM"]==dose)
        for grade, rtol in (("standard",1e-9),("tight",1e-11)):
            sol = integrate_sparse(rhs,times,relative_tolerance=rtol,absolute_tolerance=ATOL,jacobian_mode="fixed")
            if not sol["success"] or not sol["all_finite"] or not np.array_equal(sol["trajectory"][:,0],times):
                raise ValueError("Incomplete HGF receptor integration")
            state = sol["trajectory"][:,1:]
            for n in ("m_DUSP6","ppERKnuc","pRSKnuc"):
                if not np.allclose(state[:,rhs.species.index(n)],anchor[n+"_nM"],rtol=1e-5,atol=1e-9):
                    raise ValueError("Failed frozen HGF trajectory anchor " + n)
            if grade == "standard":
                coarse = state.copy()
            else:
                error = float(np.max(abs(state-coarse)/(1e-9+1e-5*np.maximum(abs(state),abs(coarse)))))
                state_errors[group] = error
                if error > 1:
                    raise ValueError("Failed whole-state convergence")
            # One receptor-equivalent per MET molecule; every source complex is a MET dimer.
            conc = 2*state[:,idx].sum(axis=1)
            cases[group+"_"+grade] = dict(pMET_nM=conc.tolist(),pMET_nmol=(conc*volumes["Cytoplasm"]).tolist())
        print("Completed",group,file=sys.stderr,flush=True)
    scores = {}
    for grade in ("standard","tight"):
        scores[grade] = contrasts(cases["HGF_"+grade]["pMET_nM"][1:],cases["PBS_"+grade]["pMET_nM"][1:])
    eligible = {}
    for metric in ("paired","shape"):
        groups = ("HGF","PBS") if metric=="paired" else ("HGF",)
        # Conservative sum of 24 dimers' coordinate tolerances, not an experimental detection limit.
        above = all(min(cases[g+"_"+p]["pMET_nM"][1:]) > 2*len(selected)*ATOL for g in groups for p in scores)
        converged = all(a is not None and b is not None and abs(a-b)<0.01
                        for a,b in zip(scores["standard"][metric],scores["tight"][metric]))
        eligible[metric] = above and converged
    return dict(hours=[0,*HOURS],HGF_nM=40/79.7,variant_sha256=parent["variant_sha256"],
                anchor_sha256=ANCHOR_SHA,observables_sha256=OBS_SHA,cytoplasm_L=volumes["Cytoplasm"],
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),MET_dimer_species=selected,
                whole_state_max_scaled_errors=state_errors,absolute_tolerance_nM=ATOL,
                relative_tolerances=[1e-9,1e-11],sum_coordinate_absolute_tolerance_nM=2*len(selected)*ATOL,
                cases=cases,log2_contrasts=scores,numerically_eligible=eligible)


def observed(matrix_text):
    reader = csv.DictReader(io.StringIO(matrix_text,newline=""),strict=True)
    header = reader.fieldnames or []
    names = [f"{ligand}_{h}" for ligand in ("HGF","PBS") for h in HOURS]
    if not header or header[0]!="antibody" or len(header)!=len(set(header)) or not set(names)<=set(header):
        raise ValueError("Unexpected RPPA columns")
    selected = [r for r in reader if r["antibody"] == ROW]
    if len(selected)!=1:
        raise ValueError("Expected a single MET activation-loop antibody row")
    values = [float(selected[0][n]) for n in names]
    if not all(map(math.isfinite,values)):
        raise ValueError("Nonfinite RPPA value")
    treated, vehicle = values[:5],values[5:]
    return dict(paired=[a-b for a,b in zip(treated,vehicle)],shape=[a-treated[0] for a in treated[1:]],
                HGF_L4_log2=treated,PBS_L4_log2=vehicle)


def assess(predicted, measured, eligible):
    if len(predicted) != len(measured) or not measured:
        raise ValueError("Unmatched contrast series")
    errors = [abs(p-o) for p,o in zip(predicted,measured)] if eligible else None
    return dict(observed_log2=measured,observed_fold=[2**x for x in measured],
                model_log2=predicted,model_fold=[2**x if x is not None else None for x in predicted],
                mae_log2=mean(errors) if eligible else None,no_change_mae_log2=mean(abs(o) for o in measured),
                numerical_eligibility=eligible)


def score(digest):
    forecast = json.loads(checked(FORECAST.read_bytes(),digest))
    checked(Path(__file__).read_bytes(),forecast["runner_sha256"])
    with urlopen(MATRIX_URL,timeout=45) as response:
        matrix = response.read(MATRIX_SIZE+1)
    y = observed(checked(matrix,MATRIX_SHA256).decode())
    return dict(forecast_sha256=digest,source="syn20573132.1",matrix_sha256=MATRIX_SHA256,matrix_url=MATRIX_URL,
                row=ROW,hours=list(HOURS),HGF_L4_log2=y["HGF_L4_log2"],PBS_L4_log2=y["PBS_L4_log2"],
                scores={m:assess(forecast["log2_contrasts"]["tight"][m],y[m],ok)
                        for m,ok in forecast["numerically_eligible"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-forecast-sha256",help="Score an already committed forecast")
    args = parser.parse_args()
    report = score(args.score_forecast_sha256) if args.score_forecast_sha256 else predict()
    output = ROOT/"results/hgf_met_observation.json" if args.score_forecast_sha256 else FORECAST
    with output.open("x") as stream:
        json.dump(report,stream,separators=(",",":"),allow_nan=False)
        stream.write("\n")
