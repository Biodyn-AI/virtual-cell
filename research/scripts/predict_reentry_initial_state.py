"""Predict S and G2/M percentages after serum refeeding from measured starting fractions."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from reentry_initial_state import INITIAL_LOCK, MODES, MODELS, mixture


def predict(frozen,hours,s_percent,g2m_percent,mode,model="native_gamma",eligibility=None):
    if sha256(frozen.read_bytes()).hexdigest()!=INITIAL_LOCK:
        raise ValueError("Unrecognized frozen initial-state fit")
    x=np.asarray(hours,dtype=float)
    z=np.asarray([s_percent,g2m_percent],dtype=float)/100
    if x.ndim!=1 or not len(x) or not np.all(np.isfinite(x)) or np.any(x<0) or np.any(x>72):
        raise ValueError("Supply finite hours from 0 through 72")
    if not np.all(np.isfinite(z)) or np.any(z<0) or sum(z)>1:
        raise ValueError("Starting percentages must be nonnegative and add to at most 100")
    fit=json.loads(gzip.decompress(frozen.read_bytes()))
    if mode not in MODES or model not in MODELS:raise ValueError("Unknown phase model")
    rec=fit["models"][model]
    eligible=rec["q"][mode]["all"] if eligibility is None else float(eligibility)
    fractions=mixture(np.array(rec["counts"]),fit["initial_cohorts"][mode],*z,eligible)
    values=[np.interp(x,fit["hours"],100*y) for y in fractions.T]
    return {"hours":x.tolist(),"S_percent":values[0].tolist(),"G2M_percent":values[1].tolist(),
            "other_percent":(100-values[0]-values[1]).tolist(),"background":mode,"timing":model,
            "eligible_fraction":eligible,"starting_S_percent":s_percent,"starting_G2M_percent":g2m_percent,
            "fit_sha256":INITIAL_LOCK}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours",nargs="+",required=True,type=float)
    p.add_argument("--starting-s",required=True,type=float,help="Measured percent in S at refeeding")
    p.add_argument("--starting-g2m",required=True,type=float,help="Measured percent in G2/M at refeeding")
    p.add_argument("--background",required=True,choices=MODES)
    p.add_argument("--timing",default="native_gamma",choices=MODELS)
    p.add_argument("--eligible",type=float,help="Optional recruitment fraction 0–1 among remaining cells")
    a=p.parse_args()
    frozen=Path(__file__).resolve().parents[1]/"results/reentry_initial_state_frozen.json.gz"
    print(json.dumps(predict(frozen,a.hours,a.starting_s,a.starting_g2m,a.background,a.timing,a.eligible),indent=2))
