"""Reconstruct lagged CDK2 summaries and independently annotated cell-cycle fates."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from daughter_reporter_source import ARMS, SHEETS, SOURCE_SHA, TRAIN_HOURS, paired_cells, window_pair
from lineage_clock import save
from phase_exit_challenge import HASH
from rb_independent_division import digest

PRIMARY=(4.4,10.4,16.4)
REPEAT=(1,7,13)
PULSES=(0,2,4,6)
PULSE_HOURS=(0,4)


def rolling(signal,first):
    """Trailing five-frame median, with at least three visible positive DHB ratios."""
    values=np.asarray(signal,dtype=float).copy()
    values[:first]=np.nan
    values[(values<=0)|~np.isfinite(values)]=np.nan
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(values,(4,0),constant_values=np.nan),5)
    count=np.isfinite(windows).sum(axis=1)
    ordered=np.sort(windows,axis=1)
    index=np.arange(len(values))
    median=(ordered[index,np.maximum(0,count-1)//2]+ordered[index,count//2])/2
    return np.where(count>=3,median,np.nan)


def history(smoothed,frame,first):
    if frame-15<first or not np.isfinite(smoothed[[frame,frame-15]]).all():
        return None
    # The earliest rolling value may itself use four preceding frames. Crop
    # those out too, so every contributing raw reading is within eight hours.
    start=max(first,frame-40)
    profile=smoothed[min(frame,start+4):frame+1]
    observed=profile[np.isfinite(profile)]
    level=float(smoothed[frame])
    previous=float(smoothed[frame-15])
    peak=float(observed.max())
    sustained=profile>.7
    low=np.flatnonzero(~sustained)
    high_run=len(profile) if len(low)==0 else len(profile)-1-int(low[-1])
    pairs=np.isfinite(profile[1:])&np.isfinite(profile[:-1])
    falling=float((np.diff(profile)[pairs]<-.01).mean()) if pairs.any() else 0.
    return dict(cdk2=level,prior_cdk2=previous,peak=peak,drop=peak-level,
                high_fraction=float((observed>.7).mean()),high_run=high_run/5.,
                falling=falling,coverage=float(len(observed)/len(profile)))


def timed_rows(arm,ident,birth,division,exit_time,cdk,apc,clocks):
    if not -12<=birth<=0:
        return []
    first=round(5*(12+birth))
    smoothed=rolling(cdk,first)
    rows=[]
    for hour in clocks:
        frame=round(5*(12+hour))
        age=round(hour-birth,1)
        if not 6<=age<=30 or not np.isfinite(cdk[frame]) or cdk[frame]<=0:
            continue
        if any(event is not None and event<=hour for event in (division,exit_time)):
            continue
        features=history(smoothed,frame,first)
        if features is None:
            continue
        phase,prior=window_pair(apc,cdk,frame)
        lag,lag_prior=window_pair(apc,cdk,frame-6)
        if any(v is None for v in (phase,prior,lag,lag_prior)):
            continue
        visible=np.isfinite(cdk[frame+30]) and cdk[frame+30]>0
        rows.append(dict(**features,id=ident,arm=arm,hour=hour,age=age,active=arm!="DMSO",
                         field=f"{arm}@{hour}",apc=phase,prior_apc=prior,lag_apc=lag,lag_prior_apc=lag_prior,
                         exit=exit_time is not None and exit_time<=hour+6,
                         resolved=bool(visible or exit_time is not None or division is not None)))
    return rows


def timed(workbook):
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Unexpected original paired-fate workbook")
    book=load_workbook(workbook,read_only=True,data_only=True)
    groups={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            rows=[]
            for cell in paired_cells(book,sheet):
                rows.extend(timed_rows(arm,*cell,TRAIN_HOURS+PRIMARY+REPEAT))
            groups[arm]=rows
    finally:
        book.close()
    return groups


def pulse(path,number,hours=PULSE_HOURS):
    if digest(path)!=HASH[number]:
        raise ValueError("Unexpected original pulse workbook")
    sheet="Fig. 2j" if number==11 else "ED Fig. 6g"
    agent="HU" if number==11 else "thymidine"
    book=load_workbook(path,read_only=True,data_only=True)
    records=[]
    try:
        for duration in PULSES:
            iterator=iter(book[f"{sheet} ({duration}hrs)"].values)
            header=next(row for row in iterator if row[2]=="Time since treatment (hrs)")
            if not np.allclose(header[3:164],np.arange(-40,121)/5) or header[165] not in (
                    "Fate (0=mitosis, 1=cell cycle exit)", "Fate (Mitosis=0, Cell cycle exit =1)"):
                raise ValueError("Pulse export lacks the expected time grid or fate key")
            seen=set()
            for row in iterator:
                if not isinstance(row[2],int):
                    continue
                ident=row[2]
                if ident in seen or row[165] not in (0,1):
                    raise ValueError("Ambiguous pulse cell identifier or fate")
                seen.add(ident)
                signal=np.array(row[3:164],dtype=float)
                smoothed=rolling(signal,0)
                for hour in hours:
                    at=round(5*(8+hour))
                    features=history(smoothed,at,0)
                    if features is None or not np.isfinite(signal[at]) or signal[at]<=0:
                        continue
                    # Compare equal-length input windows between the two source
                    # series. Missing observations have an explicit fingerprint.
                    observed=np.nan_to_num(signal[at-40:at+1],nan=-1.).round(4).astype("<f8")
                    records.append(dict(**features,id=f"{duration}/{ident}",hour=hour,arm=agent,duration=duration,
                                  field=f"{agent}@{duration}",prefix=hashlib.sha256(observed.tobytes()).hexdigest(),
                                  exit=bool(row[165]),resolved=True))
    finally:
        book.close()
    return records


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("workbook","hu","thymidine","output"):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    save(args.output,dict(timed=timed(args.workbook),pulses={"HU":pulse(args.hu,11),"thymidine":pulse(args.thymidine,19)},
         sources=[digest(p) for p in (args.workbook,args.hu,args.thymidine)]))
