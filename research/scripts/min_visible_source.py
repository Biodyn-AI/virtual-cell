"""Extract left-truncated and birth-anchored division decisions from all visible Min tracks."""
import argparse
from hashlib import sha256
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat

from division_counts import ledger
from lineage_clock import load

TRAIN=tuple(range(6,43,6))
TEST=tuple(range(8,45,6))
CALIBRATION=tuple(range(10,47,6))
FIELDS=tuple(f"cellinfo_{well}_12_{site}" for well in range(1,5) for site in (1,2))


def reporter_window(ratio,now):
    if now<0:
        return np.full(len(ratio),np.nan)
    window=ratio[:,max(0,now-4):now+1]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore","All-NaN slice encountered",RuntimeWarning)
        level=np.nanmedian(window,axis=1)
    level[np.isfinite(window).sum(1)<3]=np.nan
    return level


def feature_rows(visible,ratio,birth,now):
    ids=np.flatnonzero(visible[:,now])
    history=visible[ids,:now+1]
    first=np.argmax(history,axis=1)
    # The most recent contiguous segment may be younger than the same track ID.
    last_gap=np.where(~history,np.arange(now+1),-1).max(1)
    age=np.where((birth[ids]>=0)&(birth[ids]<=now),(now-birth[ids])/5,-1.)
    levels=np.where(history,ratio[ids,:now+1],np.nan)
    return np.column_stack([ids+1,age,(now-first)/5,(now-last_gap-1)/5,
                            reporter_window(levels,now),reporter_window(levels,now-15)])


def prepare(raw):
    inventory=load(raw/"hms_growth_adaptive_input.json.gz")
    packed={}
    for field in FIELDS:
        path=raw/(field+".mat")
        if sha256(path.read_bytes()).hexdigest()!=inventory["sha256"][path.name]:
            raise ValueError(f"Unrecognized movie {field}")
        cells=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        visible,birth,_,division,starts,ends,splits=ledger(cells)
        counts=visible.sum(0)
        np.testing.assert_array_equal(counts,inventory["Min"][field]["counts"])
        ratio=np.full(visible.shape,np.nan)
        for i,c in enumerate(cells):
            raw_measurements=np.asarray(c.raw)
            # Padding and intermittent missing positions cannot supply reporter readings.
            n=min(len(raw_measurements),visible.shape[1])
            num=raw_measurements[:n,12];denom=raw_measurements[:n,10]
            valid=visible[i,:n]&np.isfinite(num)&np.isfinite(denom)&(num>0)&(denom>0)
            np.divide(num,denom,out=ratio[i,:n],where=valid)
        for h in sorted(TRAIN+TEST+CALIBRATION):
            now=5*h;end=now+30
            x=feature_rows(visible,ratio,birth,now)
            ids=x[:,0].astype(int)-1
            event=(division>now)&(division<=end)
            observed=event[ids]|visible[ids,end:].any(axis=1)
            y=event[ids]
            later=int(event.sum()-y.sum())
            start,stop=(int(arr[now+1:end+1].sum()) for arr in (starts,ends))
            totals=[counts[now],counts[end],counts[now-30],int(y.sum()),later,start,stop]
            if counts[now]+int(event.sum())+start-stop!=counts[end] or event.sum()!=splits[now+1:end+1].sum():
                raise ValueError("Six-hour ledger did not balance")
            key=f"{field}_{h}_"
            packed.update({key+"features":x,key+"event":y,key+"resolved":observed,
                           key+"totals":np.array(totals,dtype=int)})
        del cells,ratio,visible
    return packed


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path);cli.add_argument("output",type=Path)
    a=cli.parse_args()
    np.savez_compressed(a.output,**prepare(a.raw))
