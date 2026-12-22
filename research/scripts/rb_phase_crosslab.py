"""Freeze total-RB transfer to Zhang and continuous MEK inhibition to the Miller collection."""
import argparse
import gzip
import hashlib
import json
from math import exp, log
from pathlib import Path

import numpy as np

from rb_phase import RB, CELL_CYCLE, exchange, pools, percent
from rb_phase_min_drug import read_gz
from rb_phase_turnover import native_source


def zhang(folder):
    obs = json.loads((folder / "worster_prb_observations.json").read_text())
    cycling = obs["percent_pRb_positive"]["insulin"][-1] / 100
    persistence = exp(-log(2) * 48 / 6.4)
    slow_over_fast = 6.4 / 37.3
    base = {"unchanged":1., "complete_switch":slow_over_fast + (1-slow_over_fast) * persistence,
            "mixed_switch":1 - cycling * (1 - slow_over_fast) * (1 - persistence)}
    hashes = {}
    for variant in ("original","measured"):
        p = folder / f"rb_phase_drug_{variant}_CDK46i.json.gz"
        drug = read_gz(p)
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        if variant == "original":
            refs = read_gz(folder / "rb_phase_min_frozen.json.gz")["curves"]
            ctrl, deprived = refs["control"], refs["withdrawal"]
        else:
            refs = read_gz(folder / "rb_phase_turnover_measured_worster_min.json.gz")["curves"]
            ctrl, deprived = refs["full"],refs["vehicle"]
        t = drug["hours"].index(48)
        denominator = pools(ctrl)["total"][t]
        for act,row in drug["curves"].items():
            base[f"{variant}/{act}"] = float(pools(row)["total"][t] / denominator)
        base[variant + "/as_withdrawal"] = float(pools(deprived)["total"][t] / denominator)
    return {"drug":"palbociclib 1 uM, 48 h","GAPDH_normalized_proxy":base,
            "donor_cycling_fraction":cycling,"sha256_drug_curves":hashes}


def miller(folder, variant):
    import libsbml
    from fit_erk_rna_response import background, solve
    from forecast_benary_single_cell import kinase_targets
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    xml = build_research_profile(background(),"flat90-pol2",folder)[0] if variant == "original" else native_source(variant)[0]
    doc = libsbml.readSBMLFromString(xml)
    cell = ConcentrationRHS(xml,{s:0. for s in LIGANDS})
    def feed(s):
        s = add_ligand_bolus(cell.species,exchange(cell,s),"E",3.12)
        return add_ligand_bolus(cell.species,s,"INS",10000 / 5.808)
    s = solve(cell,feed(cell.initial_state),[0.,2880.],1.e-9).y[:,-1]
    initial = feed(s)
    targets = dict(kinase_targets(doc.getModel())["MEK"].values())
    min_file = read_gz(folder / f"rb_phase_drug_{variant}_MEKi.json.gz")
    activities = {**min_file["retained_activity"],"control":1.}
    idx = [cell.species.index(s) for s in RB + CELL_CYCLE]
    hours = np.arange(0.,72.5,.5)
    curves = {}
    for arm,retained in activities.items():
        for k,v in targets.items():
            cell.roadrunner[k] = v*retained
        curves[arm] = dict(zip(RB + CELL_CYCLE,solve(cell,initial,hours*60,1.e-9).y[idx].tolist()))
    if variant == "original":
        parent = read_gz(folder / "rb_phase_min_frozen.json.gz")
        am = parent["calibration"]["none_S807_811"]
        serum_anchors = [parent["forecasts"][a]["48"]["molecular"]["S807_811"] for a in ("withdrawal","control")]
    else:
        parent = read_gz(folder / "rb_phase_turnover_measured_worster_min.json.gz")
        donor = json.loads((folder / "worster_prb_observations.json").read_text())["percent_pRb_positive"]["none"]
        am = {"model":[pools(parent["curves"][a])["S807_811"][48] for a in ("vehicle","EGF")],
              "observed":[donor[0],donor[-1]]}
        serum_anchors = [pools(parent["curves"][a])["S807_811"][96] for a in ("vehicle","full")]
    out = {}
    for key,curve in curves.items():
        amounts = pools(curve)["S807_811"][[0,48,96,144]]
        out[key] = {"molecular_nM":amounts.tolist(), "absolute":percent(amounts,am["model"],am["observed"],"lognormal").tolist(),
                    "Min_serum_calibrated":percent(amounts,serum_anchors,[2.18,86.33],"lognormal").tolist()}
    return {"retained_activity":activities,"scored_clocks":[0,24,48,72],"predictions":out,"hours":hours.tolist(),"curves":curves}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("zhang","miller"))
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--variant",choices=("original","measured"),default="original")
    args = p.parse_args()
    run = zhang(args.folder) if args.task == "zhang" else miller(args.folder,args.variant)
    run["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_bytes(gzip.compress(json.dumps(run,sort_keys=True,allow_nan=False).encode(),mtime=0))
