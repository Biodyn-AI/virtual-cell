"""Estimate continuous edge risk and age-calibrated division probability in held Clemson wells."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from lfct_growth_model import step_table
from lfct_spatial_model import FIELDS, HORIZONS, digest, fit, project, read_fields, records
from lineage_clock import save


START = 288
CUTS = (5., 10., 20., 40.)
FAMILIES = ("constant", "smooth_edge", "calibrated_stage", "edge_stage", "edge_stage_motion")


def geometry(view):
    """Preserve direction from the preceding continuation; daughters and incoming spots have no prior displacement."""
    coords, parents, children = {}, defaultdict(list), defaultdict(list)
    sites = [[] for _ in view["counts"]]
    for t, cell, x, y in view["spots"]:
        d = max(0., min(x, y, view["width"] - x, view["height"] - y))
        coords[cell] = (t, d, int(np.searchsorted(CUTS,d,side="right")))
        sites[t].append(cell)
    for a,b in view["edges"]:
        if coords[b][0] == coords[a][0]+1:
            parents[b].append(a)
            children[a].append(b)
    movement, daughters = np.zeros((5,5),int), np.zeros((5,5),int)
    arrivals = np.zeros(5,int)
    location, direction, present = [], [], Counter()
    history = {}
    for t, cells in enumerate(sites):
        next_history = {}
        for cell in cells:
            _, distance, band = coords[cell]
            age, born, motion = 0, 0, 0.
            clean_parent = False
            if len(parents[cell]) == 1:
                parent, = parents[cell]
                kids = children[parent]
                clean_parent = len(kids) in (1,2) and all(len(parents[k])==1 for k in kids)
                if clean_parent:
                    _, earlier_d, earlier_band = coords[parent]
                    if len(kids)==1:
                        movement[earlier_band,band] += 1
                        born, old_age = history[parent]
                        age = old_age + 1
                        motion = np.tanh((earlier_d-distance)/5.)
                    else:
                        daughters[earlier_band,band] += 1
                        born = 1
            if t>0 and not clean_parent:
                arrivals[band] += 1
            next_history[cell] = (born,age)
            if t < len(sites)-1:
                location.append(band)
                direction.append(motion)
            else:
                present[(band,born,age)] += 1
        history = next_history
    return {"bin":np.asarray(location,int), "motion":np.asarray(direction), "movement":movement,
            "daughters":daughters, "arrivals":arrivals, "present":present}


def logistic_fit(features, labels, prior, bounds):
    x = np.column_stack([np.ones(len(labels)), *features])
    prior = np.asarray(prior)
    def objective(theta):
        exposure = x @ theta
        delta = theta-prior
        return np.sum(np.logaddexp(0.,exposure)-labels*exposure)+.5*np.dot(delta,delta), x.T@(expit(exposure)-labels)+delta
    opt = minimize(objective,prior,bounds=bounds,jac=True,method="L-BFGS-B")
    if not opt.success:
        raise ValueError("Failed calibrated logistic fit: "+opt.message)
    return opt.x.tolist()


def stage_feature(born, age, constant):
    return logit(np.clip(step_table(.25,385)[born,age],1.e-5,1.-1.e-5)) - logit(constant)


def fit_fine(samples, geometries):
    event = np.concatenate([s["events"] for s in samples])
    _, _, born, age, kind = event.T
    dist = np.concatenate([s["distance"] for s in samples])
    motion = np.concatenate([g["motion"] for g in geometries])
    cdiv = float((np.sum(kind==1)+.5)/(len(kind)+1))
    nondiv = kind!=1
    cend = float((np.sum(kind==2)+.5)/(nondiv.sum()+1))
    pos = np.log1p(np.maximum(0,dist[nondiv])/5.)
    div = logistic_fit([stage_feature(born,age,cdiv)],kind==1,[logit(cdiv),1.],[(-18,4),(0,2)])
    limits = [(-18,8),(-12,0)]
    end = logistic_fit([pos],kind[nondiv]==2,[logit(cend),0.],limits)
    directional = logistic_fit([pos,motion[nondiv]],kind[nondiv]==2,[*end,0.],[*limits,(0,8)])
    def flux(key):
        counts = np.eye(5) + sum(g[key] for g in geometries)
        return (counts/counts.sum(1,keepdims=True)).tolist()
    bands = np.concatenate([g["bin"] for g in geometries])
    strip_risk = []
    for b, fallback in enumerate([2.5,7.5,15.,30.,75.]):
        subset = np.maximum(0,dist[nondiv & (bands==b)])
        positions = subset if len(subset) else np.array([fallback])
        strip_risk.append(float(np.mean(expit(end[0] + end[1]*np.log1p(positions/5.)))))
    return {"constant_div":cdiv, "constant_end":cend, "division":div, "ending":end, "ending_motion":directional,
            "strip_risk":strip_risk,"movement":flux("movement"),"daughters":flux("daughters"),
            "arrivals":(sum(g["arrivals"] for g in geometries)/len(kind)).tolist()}


def fitted_probs(model, method, distance, motion, born, age):
    if "stage" in method:
        a,b = model["division"]
        p_div = expit(a+b*stage_feature(born,age,model["constant_div"]))
    else:
        p_div = np.full_like(distance,model["constant_div"],dtype=float)
    if "edge" in method:
        position = np.log1p(np.maximum(0,distance)/5.)
        if "motion" in method:
            a,b,c = model["ending_motion"]
            odds = a+b*position+c*motion
        else:
            a,b = model["ending"]
            odds = a+b*position
        conditional = expit(odds)
    else:
        conditional = model["constant_end"]
    return p_div, (1.-p_div)*conditional


def project_fine(present, model, method):
    bins = max(k[2] for k in present)+max(HORIZONS)+1
    live = np.zeros((5,2,bins))
    for key, count in present.items():
        live[key] = count
    strip, born, age = np.indices(live.shape)
    distances = np.zeros_like(age)
    p_div, _ = fitted_probs(model,method,distances,distances,born,age)
    conditional = np.asarray(model["strip_risk"])[strip] if "edge" in method else model["constant_end"]
    closed = method=="calibrated_stage_closed"
    p_end = 0. if closed else (1.-p_div)*conditional
    path = []
    for _ in range(max(HORIZONS)):
        next_live = np.zeros_like(live)
        survivors = live*(1.-p_div-p_end)
        next_live[:,:,1:] = np.einsum("zs,zba->sba",model["movement"],survivors[:,:,:-1])
        next_live[:,1,0] = 2*(live*p_div).sum(axis=(1,2)) @ model["daughters"]
        if not closed:
            next_live[:,0,0] = np.asarray(model["arrivals"])*live.sum()
        live = next_live
        path.append(live.sum())
    return np.asarray(path)[np.asarray(HORIZONS)-1].tolist()


def freeze(raw, results):
    views = read_fields(raw,results,START)
    samples = {n:records(v) for n,v in views.items()}
    geom = {n:geometry(v) for n,v in views.items()}
    frozen = {}
    for key in FIELDS:
        donors = [n for n,v in views.items() if v["well"]!=views[key]["well"]]
        if len(donors)!=6:
            raise ValueError("Donor physical wells overlap")
        coarse = fit([samples[n] for n in donors])
        fine = fit_fine([samples[n] for n in donors],[geom[n] for n in donors])
        counts = {m: project_fine(geom[key]["present"],fine,m) for m in
                  ("constant","smooth_edge","calibrated_stage","edge_stage","calibrated_stage_closed")}
        for m in ("stage_spatial","stage","spatial","stage_closed"):
            counts["coarse_"+m] = project(samples[key]["present"],coarse,HORIZONS,m)
        earlier, current = views[key]["counts"][192], views[key]["counts"][START]
        h = np.array(HORIZONS)
        folds = [np.array(views[n]["counts"])[192+h]/views[n]["counts"][192] for n in donors]
        counts.update(persistence=[current]*4,previous_linear=np.maximum(0,current+(current-earlier)*h/96).tolist(),
                      previous_exponential=(current*(current/earlier)**(h/96)).tolist(),
                      donor_previous=(current*np.exp(np.median(np.log(folds),axis=0))).tolist())
        frozen[key] = {"well":views[key]["well"],"anchor":current,"donors":donors,"fine":fine,"coarse":coarse,"counts":counts}
    return {"forecast_frame":START,"target_frames":(START+np.array(HORIZONS)).tolist(),"fields":frozen,
            "model_sha256":digest(Path(__file__)),"ancestor_sha256":digest(Path(__file__).with_name("lfct_spatial_model.py")),
            "plan_sha256":digest(Path(__file__).resolve().parents[1]/"docs/LFCT_SPATIAL_DAY4_PLAN.md")}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","results","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    save(args.output,freeze(args.raw,args.results))
    print(digest(args.output))
