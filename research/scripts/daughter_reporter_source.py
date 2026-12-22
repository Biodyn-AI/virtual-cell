"""Prepare decision-time reporter histories from the original mammary-cell movies."""
import argparse
from itertools import zip_longest
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from lineage_clock import load, save
from rb_independent_division import ARMS, SHEETS, SOURCE_SHA, digest

TRAIN_HOURS=(0,6,12,18)
INTERMEDIATE=(3,9,15)
LATE=(21,)


def window_pair(signal,cdk,now):
    """The CDK2 channel marks visible Cornwell frames. Observed APC zero is meaningful."""
    def observed_median(end):
        if end<4:
            return None
        samples=signal[end-4:end+1]
        mask=cdk[end-4:end+1]
        keep=np.isfinite(samples)&(samples>=0)&np.isfinite(mask)&(mask>0)
        return float(np.median(samples[keep])) if keep.sum()>=3 else None
    return observed_median(now),observed_median(now-15)


def agree(cdk_row,apc_row):
    # Check independent event annotations as well as cell identity before pairing
    # channels. Neither the G2-exit annotation nor future events are predictors.
    if cdk_row is None or apc_row is None or cdk_row[0]!=apc_row[0] or cdk_row[209:212]!=apc_row[209:212]:
        raise ValueError("Paired sheets disagree about cell identity or event annotations")


def decision_rows(arm,ident,birth,division,cdk,apc,clocks=TRAIN_HOURS+INTERMEDIATE+LATE):
    if not -12<=birth<=0:
        return []
    if division is not None and division<=birth:
        raise ValueError("Nonincreasing mitosis times")
    rows=[]
    for hour in sorted(clocks):
        age=round(hour-birth,1)
        now=5*(12+hour)
        if not 6<=age<=30 or (division is not None and division<=hour) or not (np.isfinite(cdk[now]) and cdk[now]>0):
            continue
        level,earlier=window_pair(cdk,cdk,now)
        phase,earlier_phase=window_pair(apc,cdk,now)
        lag_phase,lag_prior=window_pair(apc,cdk,now-6)
        event=division is not None and division<=hour+6
        resolved=event or (np.isfinite(cdk[now+30]) and cdk[now+30]>0) or (division is not None and division>hour+6)
        rows.append(dict(id=ident,arm=arm,field=f"{arm}@{hour}",active=arm!="DMSO",age=age,hour=hour,
                         cdk2=level,prior_cdk2=earlier,apc=phase,prior_apc=earlier_phase,lag_apc=lag_phase,lag_prior_apc=lag_prior,y=event,resolved=bool(resolved)))
    return rows


def paired_cells(book,sheet):
    def source(name):
        rows=iter(book[name].values)
        header=next(r for r in rows if r[0]=="Time relative to treatment (hrs)")
        if not np.allclose(header[1:208],np.arange(-60,147)/5) or header[209].strip()!="Time of 1st mitosis":
            raise ValueError("Unexpected reporter time or event columns")
        return (r for r in rows if isinstance(r[0],int))
    cdk_sheet=f"ED Fig. 3a CDK2 ({sheet})"
    apc_sheet=next(s for s in book.sheetnames if s.strip()==f"ED Fig. 3a APC ({sheet})")
    seen=set()
    for c,a in zip_longest(source(cdk_sheet),source(apc_sheet)):
        agree(c,a)
        if c[0] in seen:
            raise ValueError("Repeated source cell ID")
        seen.add(c[0])
        def event_time(value):
            return float(value) if isinstance(value,(int,float)) and np.isfinite(value) else None
        yield c[0],float(c[209]),event_time(c[210]),event_time(c[211]),np.array(c[1:208],float),np.array(a[1:208],float)


def cornwell(workbook):
    from openpyxl import load_workbook
    if digest(workbook)!=SOURCE_SHA:
        raise ValueError("Unexpected original Cornwell workbook")
    book=load_workbook(workbook,read_only=True,data_only=True)
    groups={}
    try:
        for arm,sheet in zip(ARMS,SHEETS):
            rows=[]
            for ident,birth,division,exit_time,cdk,apc in paired_cells(book,sheet):
                rows.extend(decision_rows(arm,ident,birth,division,cdk,apc))
            groups[arm]=rows
    finally:
        book.close()
    return {"source_sha256":SOURCE_SHA,"groups":groups}


def min_movies(movies,ledgers):
    groups={};hashes={}
    paths=sorted(movies.glob("cellinfo_*.mat"))
    if len(paths)!=8:
        raise ValueError("Expected eight original Min movies")
    for path in paths:
        ledger=load(ledgers/(path.stem+".json.gz"))
        if digest(path)!=ledger["mat_sha256"]:
            raise ValueError("Original Min movie and enrollment ledger differ")
        tracks=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["cells"])["cells"]
        rows=[]
        for r in ledger["rows"]:
            ident=int(r["id"].rsplit("/",1)[1]);raw=tracks[ident-1].raw
            now=int(r["birth"]+5*r["age"]-1)
            # Two raw nuclear/cytoplasmic channels reproduce the source DHB
            # trajectory. Restrict access to the preceding 20 frames of this cell.
            recent=raw[now-19:now+1]
            with np.errstate(divide="ignore",invalid="ignore"):
                ratio=recent[:,12]/recent[:,10]
            val,prev=window_pair(ratio,ratio,19)
            rows.append(dict(id=r["id"],field=r["field"],age=r["age"],hour=0,active=False,cdk2=val,
                             prior_cdk2=prev,known=r["mother_hours"] is not None,y=r["split"],resolved=r["resolved"]))
        groups[path.stem]=rows
        hashes[path.name]=ledger["mat_sha256"]
    return {"source_sha256":hashes,"groups":groups}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="source",required=True)
    for name,args in (("cornwell",["workbook","output"]),("min",["movies","ledgers","output"])):
        cmd=sub.add_parser(name)
        for arg in args: cmd.add_argument(arg,type=Path)
    a=parser.parse_args()
    save(a.output,cornwell(a.workbook) if a.source=="cornwell" else min_movies(a.movies,a.ledgers))
