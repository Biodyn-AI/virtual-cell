"""Audit population MWU calls near the full-panel BH decision boundary with original SciPy."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, mannwhitneyu

from competitive_crispri import dump
from competitive_luan_de import OriginalCounts
from competitive_luan_float32 import candidates
from competitive_population_render import render_target, sample_cells


def check(split, ranges, bank, predictions, output, patch):
    with np.load(bank) as frozen, np.load(predictions) as evaluated:
        targets=frozen[split+"_targets"].tolist(); genes=frozen["genes"].tolist(); counts=frozen[split+"_counts"]
        if targets!=evaluated["targets"].tolist() or genes!=evaluated["genes"].tolist():
            raise ValueError("Population precision audit axes differ")
        controls=OriginalCounts(ranges,"train",[],genes)
        sampled=sample_cells(targets,counts,len(controls.labels),split)
        report={}; corrected={}
        for idx,method in enumerate(evaluated["methods"].tolist()):
            name,law=method.split("_"); means=frozen[split+"_"+name].astype(np.float32)
            p=evaluated["p_"+method]; flagged,near,boundary=candidates(p,7781+idx)
            before=false_discovery_control(p.ravel())<.05
            max_diff=0.
            for start in range(0,len(genes),64):
                end=min(start+64,len(genes))
                if not flagged[:,start:end].any():
                    continue
                ref=controls.normalized(start,end,53912.)
                for i,j in np.argwhere(flagged[:,start:end]):
                    mu=means[i,start+j:start+j+1]
                    if law=="tiled":
                        cells=np.full(counts[i],mu[0],np.float32)
                    else:
                        cells=render_target(ref[j:j+1,sampled[i]],mu,law)[0][0]
                    value=float(mannwhitneyu(cells,ref[j],alternative="two-sided",use_continuity=True).pvalue)
                    value=value if np.isfinite(value) else 1.
                    max_diff=max(max_diff,abs(value-p[i,start+j]))
                    p[i,start+j]=value
            after=false_discovery_control(p.ravel())<.05
            positions=np.flatnonzero(flagged)
            corrected["i_"+method]=positions
            corrected["p_"+method]=p.ravel()[positions]
            if np.any((after!=before)&~near.ravel()):
                raise ValueError("Native correction changed a decision outside the checked boundary")
            report[method]=dict(checked=int(flagged.sum()),near=int(near.sum()),threshold=float(boundary),
                                changed=int((after!=before).sum()),max_absolute_difference=float(max_diff))
            print(method,report[method],flush=True)
    dump(output,report)
    np.savez_compressed(patch,**corrected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("validation","test"))
    for k in ("ranges","bank","predictions","output","patch"):
        p.add_argument(k,type=Path)
    check(**vars(p.parse_args()))
