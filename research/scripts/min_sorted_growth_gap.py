"""Locate changing log count rates relative to the shared gap in the Fig 1H movie."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from lineage_clock import save
from min_sorted_growth import source_curves, supported_count


def inspect_gap(times, counts):
    gap = int(np.argmax(np.diff(times)))
    left, right = map(float,times[gap:gap+2])
    def rate(start, end):
        a, b = (supported_count(times,counts,h) for h in (start,end))
        return float(np.log(b/a)/(end-start)) if a is not None and b is not None else None
    pre, post, across = (rate(*span) for span in ((left-6,left),(right,right+6),(left,right)))
    delta = (across-(pre+post)/2)*(right-left)/np.log(2) if None not in (pre,post,across) else None
    return {"gap_hours":right-left,"left":left,"right":right,"pre_rate":pre,"post_rate":post,
            "observed_gap_rate":across,"log2_observed_over_expected":delta,
            "interval_rates":{f"{a}-{b}":rate(a,b) for a,b in ((.2,12),(12,24),(24,30),(36,48),(48,60))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    times,wells=source_curves(args.raw)
    save(args.output,{"mat_sha256":sha256((args.raw/"Fig1H.mat").read_bytes()).hexdigest(),
                      "wells":{key:inspect_gap(times,counts) for key,counts in wells.items()}})
