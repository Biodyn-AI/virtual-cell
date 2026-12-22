"""Bound the effect of Toronto's observed cell-cycle redistribution on MYC and RNA."""
import argparse
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
# Mean bar centers in Figure 2A. Reading the horizontal bar edge separates it from an SD cap.
# Coordinates use the extracted 681 x 824 pixel original. Order is pre-G1, G1, S, G2/M.
BAR_EDGES = {
    "growing": (390.5,247,327.5,307.5), "starved": (390.5,126,386.5,366.5),
    "8": (392.5,109,394,374), "12": (396.5,185,327,364),
    "16": (397,306,265,306.5), "24": (399.5,204,346.5,321.5)}


def two_clock_limits(reference, target, variable_loading):
    ratios = np.asarray(target) / np.asarray(reference)
    low, high = min(ratios), max(ratios)
    # Each ratio of linear mixtures is a convex combination of the phase-fraction ratios.
    return (low/high,high/low) if variable_loading else (low,high)


def minimum_error(fractions, measured, variable_loading):
    fractions = np.asarray(fractions)
    nphase = fractions.shape[1]
    observed = np.asarray(measured)
    # Pin both basal amounts to one. This enforces the experiment's own-baseline unit.
    equality = np.zeros((2, 2*nphase))
    equality[0,:nphase] = equality[1,nphase:] = fractions[0]
    bounds = [(0,None)] * nphase + ([(0,None)] if variable_loading else [(1,1)]) * nphase

    def feasible(log2_error):
        bottom = fractions * (observed * 2**(-log2_error))[:,None]
        top = fractions * (observed * 2**log2_error)[:,None]
        inequalities = np.vstack((np.hstack((-fractions, bottom)), np.hstack((fractions,-top))))
        problem = linprog(np.zeros(2*nphase), A_ub=inequalities, b_ub=np.zeros(2*len(observed)),
                          A_eq=equality, b_eq=[1.,1.], bounds=bounds, method="highs")
        if problem.status not in (0,2):
            raise ValueError(problem.message)
        return problem.success

    low, high = 0., max(abs(np.log2(observed))) + 1.
    for _ in range(27):
        mid = (low+high)/2
        if feasible(mid):
            high = mid
        else:
            low = mid
    return float(high)


def normalized(edges):
    fractions = 402.-np.asarray(edges, dtype=float)
    return fractions/fractions.sum()


def evaluate(image):
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    if digest != "16264af252a7b96914e3e2e60f15da404a6fb1692b7654fee381177003eb802b":
        raise ValueError("Unexpected Figure 2A raster")
    from PIL import Image
    pixels = np.asarray(Image.open(image).convert("L"))
    for key, x in zip(BAR_EDGES,(107,157,208,309,410,562)):
        for dx, y in zip((-8,0,8,17),BAR_EDGES[key]):
            strip=pixels[int(y):int(y)+2,x+dx-3:x+dx+4]
            if (strip<185).sum(axis=1).max()<5:
                raise ValueError(f"Unreadable mean bar edge {key}/{dx}")
    source = ROOT/"results/macdougall_measured_refeeding.json.gz"
    measures=json.loads(gzip.decompress(source.read_bytes()))
    phases = {k:normalized(v[1:]) for k,v in BAR_EDGES.items()}
    # Perturb every source edge on both clocks independently by one pixel before renormalizing.
    corners = {k: [normalized(np.asarray(v[1:])+delta) for delta in product((-1,1),repeat=3)]
               for k,v in BAR_EDGES.items()}
    bounds={}
    for key,row in phases.items():
        cases={}
        for name, variable in (("equal_loading",False),("free_loading",True)):
            nominal=two_clock_limits(phases["starved"],row,variable)
            pairs = (zip(corners[key], corners[key]) if key == "starved"
                     else product(corners["starved"], corners[key]))
            displaced=[two_clock_limits(a,b,variable) for a,b in pairs]
            cases[name]=dict(nominal=nominal,outer_one_pixel=[min(q[0] for q in displaced),max(q[1] for q in displaced)])
        bounds[key]=cases
    profiles={g:{**row,"starved":1.} for g,row in measures["qpcr"].items()}
    for k, geometry in measures["blot"].items():
        profiles["MYC_9E10_"+k]={t:v["fold_vs_starved"] for t,v in geometry.items() if t in phases}
    errors={}
    for gene,row in profiles.items():
        times=["starved"]+[k for k in phases if k!="starved" and k in row]
        f=[phases[k] for k in times]
        errors[gene]={"clocks":times,"folds":[row[k] for k in times]}
        for name,var in (("equal_loading",False),("free_loading",True)):
            errors[gene][name+"_minimax_abs_log2_error"]=minimum_error(f,[row[k] for k in times],var)
    return dict(figure_sha256=digest, molecular_measurements_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                phase_order=["pre-G1","G1","S","G2/M"],bar_y_coordinates=BAR_EDGES,
                raw_fractions={k:((402.-np.asarray(v))/339.).tolist() for k,v in BAR_EDGES.items()},
                normalized_three_phases={k:v.tolist() for k,v in phases.items()},
                ranges_vs_starved=bounds, simultaneous_errors=errors)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_bytes(gzip.compress(json.dumps(evaluate(args.image),sort_keys=True,allow_nan=False).encode(),mtime=0))
