"""Prioritize still-growing wells for inspection using only live-count histories."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from count_warning import prefix, replica_growth


def priorities(curves, cutoff, budget=.1, use_replicates=False):
    if not 0 < budget <= 1 or not np.isfinite(cutoff):
        raise ValueError("Supply a finite clock and a budget fraction between zero and one")
    output, eligible = [], []
    seen = set()
    groups=defaultdict(list)
    pending=[]
    for r in curves:
        name = r["id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Each well needs a distinct nonempty string id")
        seen.add(name)
        t, y = np.asarray(r["hours"],float), np.asarray(r["counts"],float)
        if t.ndim != 1 or y.shape != t.shape or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError("Each well requires ordered distinct hours and equally many live counts")
        group = r.get("replicate_group")
        if use_replicates:
            if not isinstance(group,str) or not group:
                raise ValueError("Each well needs its same-plate and same-treatment replicate_group")
            groups[group].append((name,t,y))
        pending.append((name,t,y,group))
    for name,t,y,group in pending:
        p = prefix(t,y,cutoff)
        item = dict(id=name, eligible=bool(p and p["eligible"]))
        output.append(item)
        if item["eligible"]:
            item.update(origin=p["origin"], growth_log2_16h=p["early"] + p["late"])
            growth=item["growth_log2_16h"]
            if use_replicates:
                peer=replica_growth(groups[group],name,p["origin"])
                if peer is None:
                    item["replicate_available"]=False
                    continue
                item["replicate_available"]=True
                growth=(growth + peer)/2
            item["ranking_growth_log2_16h"]=growth
            eligible.append(item)
    if eligible:
        growth = np.array([r["ranking_growth_log2_16h"] for r in eligible])
        slots = len(eligible) * budget
        cutoff_growth = np.sort(growth)[int(np.ceil(slots))-1]
        tied_allocation = (slots - sum(growth < cutoff_growth))/sum(growth == cutoff_growth)
        for r, g in zip(eligible,growth):
            r["review_fraction"] = 1. if g < cutoff_growth else float(tied_allocation if g == cutoff_growth else 0.)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wells", type=Path, help="JSON array with id, hours, and counts for each well")
    parser.add_argument("--clock", required=True, type=float, help="Latest elapsed treatment hour allowed")
    parser.add_argument("--budget",default=.1,type=float,help="Fraction of eligible wells available to review")
    parser.add_argument("--replicates",action="store_true",help="Pool same-plate, same-dose replicate_group histories")
    args = parser.parse_args()
    print(json.dumps(priorities(json.loads(args.wells.read_text()),args.clock,args.budget,args.replicates),indent=2,allow_nan=False))
