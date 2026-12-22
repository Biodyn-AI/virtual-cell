"""Freeze the 48-hour kinase-block and next-day release in a previously held MCF10A plate."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from rb_phase import RB, CELL_CYCLE, exchange, percent, pools
from rb_phase_turnover import native_source


def read_gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(folder, variant, drug):
    import libsbml
    from fit_erk_rna_response import background, solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_ccne2_medium_release import cdk_rate
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml = (build_research_profile(background(), "flat90-pol2", folder)[0] if variant == "original"
           else native_source(variant)[0])
    doc = libsbml.readSBMLFromString(xml)
    cell = ConcentrationRHS(xml, {k:0. for k in LIGANDS})
    def feed(s):
        s = add_ligand_bolus(cell.species, exchange(cell, s), "E", 3.12)
        return add_ligand_bolus(cell.species, s, "INS", 10000 / 5.808)
    if drug == "CDK46i":
        rates = {"k320_1":cdk_rate(doc.getModel())}
        activity = {"primary":11/1011, "cellular_IC50":66/1066}
    else:
        rates = dict(kinase_targets(doc.getModel())["MEK"].values())
        donor = read_gz(folder / "lincs_pd0325901_ktr_conditional.json.gz")
        activity = {"primary":donor["mapping"][donor["primary"]]["0.12"]["residual"], "near_complete":.01}
    fed = solve(cell, feed(cell.initial_state), [0.,2880.], 1.e-9).y[:, -1]
    idx = [cell.species.index(s) for s in RB + CELL_CYCLE]
    times = np.arange(0.,48.5,.5)
    runs = {}
    for label, retention in activity.items():
        for k,v in rates.items():
            cell.roadrunner[k] = v * retention
        inhibited = solve(cell, feed(fed), times * 60, 1.e-9).y
        for k,v in rates.items():
            cell.roadrunner[k] = v
        released = solve(cell, feed(inhibited[:, -1]), times[:49] * 60, 1.e-9).y
        runs[label] = dict(zip(RB + CELL_CYCLE, np.c_[inhibited[idx],released[idx,1:]].tolist()))
    if variant == "original":
        parent = read_gz(folder / "rb_phase_min_frozen.json.gz")
        refs = {arm:parent["forecasts"][arm] for arm in ("withdrawal","control","release")}
        donor_anchors = parent["calibration"]["none_S807_811"]["model"]
    else:
        parent = read_gz(folder / "rb_phase_min_turnover_ledger.json.gz")[variant]
        refs = {arm:parent[k] for arm,k in (("withdrawal","vehicle"),("control","full"),("release","release"))}
        parent_run = read_gz(folder / f"rb_phase_turnover_{variant}_worster_min.json.gz")
        it = parent_run["hours"].index(24)
        donor_anchors = [pools(parent_run["curves"][k])["S807_811"][it] for k in ("vehicle","EGF")]
    y = json.loads((folder / "worster_prb_observations.json").read_text())["percent_pRb_positive"]["none"]
    # Only the receiving serum experiment was available at this freeze.
    serum_endpoints = [2.18,86.33]
    anchors48 = [refs[a]["48"]["molecular"]["S807_811"] for a in ("withdrawal","control")]
    anchors72 = [refs["withdrawal"]["72"]["molecular"]["S807_811"], refs["release"]["72"]["molecular"]["S807_811"]]
    predictions = {}
    for label,row in runs.items():
        marker = pools(row)["S807_811"][[96,144]]
        eligible = np.maximum(marker, np.finfo(float).tiny)
        predictions[label] = {"absolute": percent(eligible,donor_anchors,[y[0],y[-1]],"lognormal").tolist(),
                              "serum_calibrated":percent(eligible,anchors48,serum_endpoints,"lognormal").tolist(),
                              "serum_clock_specific":[float(percent(eligible[0],anchors48,serum_endpoints,"lognormal")),
                                                      float(percent(eligible[1],anchors72,[2.18,84.56],"lognormal"))],
                              "molecular_nM":marker.tolist()}
    return {"curves":runs,"hours":np.arange(0.,72.5,.5).tolist(),"variant":variant,"drug":drug,
            "kinase_parameters":rates,"retained_activity":activity,"predictions_at_48_and_72":predictions,
            "sbml_sha256":hashlib.sha256(xml.encode()).hexdigest(),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("variant",choices=("original","measured"))
    p.add_argument("drug",choices=("CDK46i","MEKi"))
    p.add_argument("output",type=Path)
    args = p.parse_args()
    report = run(args.folder,args.variant,args.drug)
    args.output.write_bytes(gzip.compress(json.dumps(report,sort_keys=True,allow_nan=False).encode(),mtime=0))
