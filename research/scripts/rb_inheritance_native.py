"""Simulate how a mother's cycle length changes the RB inherited by her daughters."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_phase import RB, exchange


def newborn(species, state):
    """Conserve nuclear RB and E2F when bound and phosphorylated RB reset at mitotic exit."""
    daughter = state.copy()
    indices = [species.index(name) for name in RB]
    daughter[species.index("E2F")] += sum(state[indices[-2:]])
    daughter[indices] = 0.
    daughter[indices[0]] = sum(state[indices])
    return daughter


def inherited_signal(curves, mother_hours, age, delayed):
    times = np.array(curves["age_hours"])
    mothers = np.array(curves["mother_hours"])
    mother = np.clip(mother_hours, mothers[0], mothers[-1])
    hi = int(np.clip(np.searchsorted(mothers,mother), 1, len(mothers)-1))
    fraction = (mother-mothers[hi-1])/(mothers[hi]-mothers[hi-1])
    active = np.asarray(curves["active_rb"])
    # Interpolate molecular concentration between simulated maternal ages.
    # A reference daughter of the same age removes the common molecular clock.
    amount = (1-fraction)*active[hi-1]+fraction*active[hi]
    reference = active[np.flatnonzero(mothers==20)[0]]
    at = age - np.arange(10.,15.5,.5) if delayed else [age]
    values = np.log2(np.interp(at,times,reference)/np.interp(at,times,amount))
    return float((values.sum()-(values[0]+values[-1])/2)/(len(values)-1) if delayed else values[0])


def simulate(tolerance):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus

    cell, _, _, fingerprint = preparation(tolerance,1)
    names = cell.species
    def feed(state):
        medium = add_ligand_bolus(names,exchange(cell,state),"E",3.12)
        return add_ligand_bolus(names,medium,"INS",10000 / 5.808)
    pre = solve(cell,feed(cell.initial_state),[0,24*60],tolerance).y[:,-1]
    background = newborn(names, feed(pre))
    maternal_ages = np.arange(4.,48.01,2.)
    period = np.r_[0.,maternal_ages]
    maternal = solve(cell,background,period*60,tolerance).y[:,1:]
    rb = [names.index(k) for k in RB]
    inherited = maternal[rb].sum(axis=0)
    ages = np.arange(0.,30.01,.5)
    active, phospho = [], []
    for amount in inherited:
        daughter = background.copy()
        daughter[rb[0]] = amount
        states = solve(cell,daughter,ages*60,tolerance).y[rb]
        active.append(states[[0,1,3,4]].sum(axis=0))
        phospho.append(states[2])
    if np.min(active)<=0 or not np.isfinite(active).all():
        raise ValueError("Undefined native inhibitory RB concentration")
    return {"model_sha256":fingerprint, "script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "rtol":tolerance, "mother_hours":maternal_ages.tolist(), "age_hours":ages.tolist(),
            "mother_total_rb":inherited.tolist(), "active_rb":np.asarray(active).tolist(),
            "hyperphosphorylated_rb":np.asarray(phospho).tolist()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--rtol",type=float,default=1e-8)
    args=parser.parse_args()
    save(args.output,simulate(args.rtol))
