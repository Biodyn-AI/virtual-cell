"""Run or score a fixed, protocol-timed deprivation sensitivity on the 24 regulated RNAs."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
MINUTES = (0,15,40,90,180,300)
DURATION = 18*3600 + 20*60
BASE = "results/gse69822_regulated_rna_forecasts.json"
RAW = "/dev/shm/vhcell-141-RNA.json"
OBS = "results/gse69822_regulated_rna_score.json"
OUT = "results/gse69822_rna_preparation.json"
PINS = {BASE:"b0bf66a7e1c36d2967d38d9be03489d8cfcb8023b49e954086ed592b24b5dabe",
        RAW:"58ff8821a44bd174a4461addc71d73837c14bb77ac0f282413c121c2a7866abb",
        OBS:"8d6b959af664911ae81cad78d81ced8ef8613160994d1f826ca4e444c56e7886"}


def read_json(path, digest):
    raw = (ROOT/path).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Input checksum "+path)
    return json.loads(raw)


def decompose(treated,control,gene):
    if len(treated)!=6 or len(control)!=6 or not all(map(math.isfinite,(*treated,*control))):
        raise ValueError("Incomplete RNA trajectories")
    if not math.isclose(treated[0],control[0],abs_tol=1e-14,rel_tol=1e-9):
        raise ValueError("Different treatment / control RNA at onset")
    if gene=="ERBB4":
        if max(map(abs,(*treated,*control)))>1e-12:
            raise ValueError("Source-zero ERBB4 became substantial; review eligibility separately")
        return dict(onset_nM=control[0],min_nM=min(*treated,*control),max_nM=max(*treated,*control),
                    egf_over_vehicle=None,vehicle_over_onset=None)
    if min(*treated,*control)<=0:
        raise ValueError("Nonpositive previously scorable RNA "+gene)
    return dict(onset_nM=control[0],egf_over_vehicle=[t/v for t,v in zip(treated,control)],
                vehicle_over_onset=[v/control[0] for v in control])


def forecast():
    import numpy as np
    from scipy.integrate import solve_ivp
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import BoundedSparseJacobian,ConcentrationRHS
    from vhcell.preincubation import preincubate,add_ligand_bolus
    from predict_dusp6_gse282654 import SOURCE

    base, saved = (read_json(p,PINS[p]) for p in (BASE,RAW))
    if (base["minutes"]!=list(MINUTES) or len(base["genes"])!=24 or base["dose_nM"]!=1.56
            or saved["variant_sha256"]!=base["variant_sha256"]):
        raise ValueError("Baseline panel identity")
    source = (ROOT/SOURCE).read_text()
    params = read_json("results/dusp6_memory_candidate.json",saved["fit_sha256"])["parameters"]
    revised = build_feedback_sbml(source,Dusp6Memory(**params))
    xml = ET.fromstring(source)
    if any("time" in node.get("definitionURL","") for node in xml.iterfind(".//{*}csymbol")):
        raise ValueError("Source clock-dependent laws")
    if list(xml.iterfind(".//{*}event")):
        raise ValueError("Source contains timed or conditional events")
    times = np.asarray(MINUTES)*60.
    result = dict(minutes=MINUTES,preparation_seconds=DURATION,EGF_added_nM=1.56,inputs=PINS,
                  relative_tolerances=[1e-9,1e-11],absolute_tolerance_nM=1e-14,
                  format="EGF/own onset = egf_over_vehicle * vehicle_over_onset, pointwise",
                  models={})
    for name,sbml,seal in (("native",source,base["source_sha256"]),("revised",revised,base["variant_sha256"])):
        if sha256(sbml.encode()).hexdigest()!=seal:
            raise ValueError("Model identity")
        rhs = ConcentrationRHS(sbml,{n:0. for n in LIGANDS})
        if any(rhs.initial_state[rhs.species.index(n)]!=0 for n in LIGANDS):
            raise ValueError("Initial free ligand is nonzero")
        free = [rhs.species.index(n) for n in LIGANDS]
        errors = {}
        for grade,rtol in (("standard",1e-9),("tight",1e-11)):
            prep = preincubate(rhs,DURATION,rtol=rtol,atol=1e-14,sample_seconds=times[1:])
            prepared = prep.y[:,-1]
            traces = {"preparation":prep.y}
            for arm,dose in (("vehicle",0.),("EGF",1.56)):
                initial = add_ligand_bolus(rhs.species,prepared,"E",dose)
                # Carry the absolute biological clock and every unperturbed state.
                sol = solve_ivp(rhs,(DURATION,DURATION+times[-1]),initial,t_eval=DURATION+times,
                                method="BDF",jac=BoundedSparseJacobian(rhs),rtol=rtol,atol=1e-14)
                if not sol.success or not np.array_equal(sol.t,DURATION+times) or not np.isfinite(sol.y).all():
                    raise ValueError("Post-pulse integration "+sol.message)
                traces[arm]=sol.y
            if grade=="standard":
                coarse = traces
            else:
                for phase,state in traces.items():
                    errors[phase]=float(np.max(abs(state-coarse[phase])/(1e-9+1e-5*np.maximum(abs(state),abs(coarse[phase])))))
                if max(errors.values())>1:
                    raise ValueError("Whole-state convergence "+str(errors))
        direct,conditioned = {},{}
        for row in base["genes"]:
            gene=row["gene"]
            idx=rhs.species.index("m_"+gene)
            frozen=row[name+"_fold"]
            baseline=row[name+"_initial_nM"]
            veh=traces["preparation"][idx,:-1]
            treated=[v*baseline for v in frozen] if frozen else row[name+"_nM"]
            if name=="revised":
                v,t = (next(c for c in saved["cases"] if c["dose_nM"]==dose) for dose in (0.,1.56))
                if v["minutes"]!=list(MINUTES) or t["minutes"]!=list(MINUTES):
                    raise ValueError("Fresh simulation time grid")
                fresh_t,fresh_v=t["RNA"][gene]["nM"],v["RNA"][gene]["nM"]
                if not np.allclose(fresh_t,treated,rtol=1e-5,atol=1e-14) or not np.allclose(fresh_v,veh,rtol=1e-5,atol=1e-14):
                    raise ValueError("Fresh RNA does not reproduce existing projection or vehicle: "+gene)
                treated,veh=fresh_t,fresh_v
            direct[gene]=decompose(treated,list(veh),gene)
            conditioned[gene]=decompose(list(traces["EGF"][idx]),list(traces["vehicle"][idx]),gene)
        result["models"][name]=dict(source_sha256=seal,whole_state_max_scaled_errors=errors,
                prepared_free_ligands_nM=dict(zip(LIGANDS,prepared[free].tolist())),
                pulse_E_nM=float(prepared[rhs.species.index("E")]+1.56),direct=direct,conditioned=conditioned)
        print("Completed",name,errors,file=sys.stderr,flush=True)
    return result


def evaluate(digest):
    from score_gse69822_regulated_rna import gene_metrics
    prediction=read_json(OUT,digest)
    measured=read_json(OBS,PINS[OBS])["genes"]
    groups={"other_22":[g for g in measured if g not in ("DUSP6","ERBB4")],"DUSP6":["DUSP6"]}
    if len(groups["other_22"])!=22 or set(measured)!=(set(groups["other_22"])|{"DUSP6","ERBB4"}):
        raise ValueError("Fixed scoring set")
    summaries={}
    for model,stages in prediction["models"].items():
        for stage in ("direct","conditioned"):
            for group,genes in groups.items():
                metrics=[]
                drift=[]
                specific=[]
                for gene in genes:
                    row=stages[stage][gene]
                    veh=row["vehicle_over_onset"]
                    ligand=row["egf_over_vehicle"]
                    own=[a*b for a,b in zip(veh,ligand)]
                    metrics.append(gene_metrics(measured[gene]["fold"],dict(own=own,ligand_only=ligand)))
                    drift.extend(abs(math.log2(v)) for v in veh[1:])
                    specific.extend(abs(math.log2(v)) for v in ligand[1:])
                key=model+"_"+stage+"_"+group
                summaries[key]=dict(genes=len(genes),points=len(drift),
                         mean_abs_vehicle_log2=mean(drift),mean_abs_ligand_log2=mean(specific),
                         drift_larger_than_ligand=sum(a>b for a,b in zip(drift,specific)),
                         methods={method:dict(mae_log2=mean(m[method]["mae_log2"] for m in metrics),
                                directions_exact=sum(m[method]["direction_correct_exact"] for m in metrics),
                                directions_0p1=sum(m[method]["direction_correct_0p1"] for m in metrics))
                                  for method in metrics[0]})
    return dict(forecast_sha256=digest,measured_saved_score_sha256=PINS[OBS],summaries=summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-sealed-forecast",help="Reuse only the saved 24-gene observed folds")
    args=parser.parse_args()
    report=evaluate(args.score_sealed_forecast) if args.score_sealed_forecast else forecast()
    path="results/gse69822_rna_preparation_score.json" if args.score_sealed_forecast else OUT
    with (ROOT/path).open("x") as stream:
        json.dump(report,stream,separators=(",",":"),allow_nan=False)
        stream.write("\n")
