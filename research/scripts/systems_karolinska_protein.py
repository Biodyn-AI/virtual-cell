"""Study 671. Score-only T-cell protein contrast. No file or network readers here."""
from collections import defaultdict
from hashlib import sha256
import math

import numpy as np

from scripts.systems_tgfb_reference import align, require


PLAN = "f11d84857740fb17b1d9d64767c438444363b2401f9ab14a08d73aef7e700864"
ASSESSMENT = "60c5d885a6443413d0380a57e812dfa363701cf055d5a9803ea1ae7ab1258949"
INVENTORY = "a8282e5c9df64b5174fa8bb9c8b0cdd77df27e7490edae487bc6d83248ea4301"
RNA = "1540184d062513e8ea83620644507dac2fcb7f6d39d69016daf23d6cfcd7eaf6"
RNA_RECEIPT = "d47138bc6fc27cc906c900662507e04922a0e28222dc14d5f83db1365b052c6e"


def authenticated(blob, inventory, etag):
    """Match the original compressed ranges before interpreting spreadsheet structure."""
    require(inventory["size"]==len(blob) and inventory["etag"]==etag,"Source changed")
    require(bool(inventory["requests"]),"Missing archive-range authentication")
    for record,pin in inventory["requests"]:
        start,end = map(int,record.split("-"))
        require(0<=start<=end<len(blob) and sha256(blob[start:end+1]).hexdigest()==pin,
                "Archive byte range mismatch")
    return sha256(blob).hexdigest()


def pair_columns(headers,donors):
    """headers maps column keys to independently confirmed, canonical assay labels."""
    require(len(donors)==len(set(donors))==3 and all(donors),"Require three distinct pairs")
    if set(donors)==set("ABD"):
        require(tuple(donors)==tuple("ABD"),"Expected order A, B and D")
    relevant = [(v,k) for k,v in headers.items() if v.startswith(("G02_T04_","G03_T04_"))]
    by_label = dict(relevant)
    expected = {f"{arm}_T04_{d}" for d in donors for arm in ("G02","G03")}
    require(len(relevant)==6 and set(by_label)==expected,"Missing, extra or repeated channel")
    return [(by_label[f"G02_T04_{d}"],by_label[f"G03_T04_{d}"]) for d in donors]


def unique_accessions(genes,rows):
    """Fallback only if the entire source has no gene symbol annotation column."""
    owners=defaultdict(set)
    for row in rows:
        if row["status"]=="Approved":
            for label in row["uniprot_ids"].split("|"):
                if label:
                    owners[label].add(row["symbol"])
    coding=set(genes)
    return {k:next(iter(v)) for k,v in owners.items() if len(v)==1 and v<=coding}


def extract(genes,lookup,records,pairs,unit):
    """Each record is (identifier string, excluded by technical flags, six-value mapping)."""
    require(unit in ("linear","log2"),"Unknown scale")
    require(len(pairs)==3 and len({c for p in pairs for c in p})==6,"Invalid pairs")
    def aligned_rows():
        for label,flagged,row in records:
            group={x.strip() for x in label.split(";") if x.strip()}
            if flagged or len(group)!=1:
                continue
            values=np.array([[np.nan if row.get(c) in (None,"","NA") else float(row[c])
                              for c in pair] for pair in pairs])
            # Count assigned rows even when measurements are missing, so duplicates fail.
            if not np.isfinite(values).all() or (unit=="linear" and np.any(values<=0)):
                values[:]=np.nan
            elif unit=="linear":
                values=np.log2(values)
            yield group.pop(),values[:,1]-values[:,0]

    replicates=align(genes,lookup,aligned_rows(),width=3)
    means=replicates.mean(1,keepdims=True)
    return dict(genes=genes,minutes=np.array([1440]),log2fc=means,valid=np.isfinite(means),
                replicates=replicates)


def verify(packet,lookup,records,headers,donors,unit):
    """Literal reassembly by label with scalar direct ratios and explicit omissions."""
    require(unit in ("linear","log2"),"Unverified scale")
    by_gene=defaultdict(list)
    for annotation,flagged,row in records:
        members=[x.strip() for x in annotation.split(";") if x.strip()]
        if not flagged and members and members.count(members[0])==len(members):
            if members[0] in lookup:
                by_gene[lookup[members[0]]].append(row)
    members_by_label={v:k for k,v in headers.items()}
    literal=np.full((len(packet["genes"]),3),np.nan)
    for i,gene in enumerate(packet["genes"]):
        if len(by_gene[gene])!=1:
            continue
        row=by_gene[gene][0]
        effects=[]
        for d in donors:
            values=[row.get(members_by_label[f"G0{g}_T04_{d}"]) for g in (2,3)]
            if any(v in (None,"","NA") for v in values):
                break
            c,t=map(float,values)
            if not (math.isfinite(c) and math.isfinite(t)) or (unit=="linear" and min(c,t)<=0):
                break
            effects.append(t-c if unit=="log2" else math.log2(t/c))
        if len(effects)==3:
            literal[i]=effects

    expected=np.isfinite(literal).all(1,keepdims=True)
    np.testing.assert_array_equal(packet["valid"],expected)
    direct=packet["replicates"]
    total=literal[:,0]+literal[:,1]+literal[:,2]
    checks=[(direct,literal),(packet["log2fc"],total[:,None]/3)]
    for omitted in range(3):
        checks.append((np.delete(direct,omitted,axis=1).mean(1),(total-literal[:,omitted])/2))
    gap=0.
    for left,right in checks:
        np.testing.assert_allclose(left,right,atol=1.e-12,rtol=0.)
        gap=max(gap,float(np.max(abs(left-right),where=np.isfinite(right),initial=0.)))
    return gap
