"""Audit numerical copies of the 894 nominee without changing its original test."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_cd4_transfer_score as old
from scripts.systems_cd4_transfer import inputs,prior,check

LOCK = '3f227d56e691716cb69f5f3b0a6ad91a243b3cc3c615df47377f0ed305fb50c5'
ORIGINAL = 'd45fb7a0ebcc9a24eb60ae4dbab32d2f1aabf009eb1f374d41eba34f74a6252c'
VERIFIER = '08f299d92f61920519bcc818a5b4276effe087807ef9bd7ed0e0b297dadd76e1'
HISTORY = inputs.BASE/'2026-12-19-systems-cd4-transfer'


def matches(p,spec,chosen):
    """Use a lower bound from 64 cells to screen, then check every possible tie."""
    keep = [k for k in range(len(spec)) if k!=chosen]
    def delta(rows,k):
        i,j,a = spec[k]
        return abs(a*rows[:,i]+(1-a)*rows[:,j]-rows[:,chosen]).max()
    lower = sorted((delta(p[:64],k),k) for k in keep)
    minimum = np.inf
    tied = []
    for bound,k in lower:
        if bound>max(1.e-12,minimum):
            break
        gap = delta(p,k)
        if gap<=1.e-12:
            tied.append(k)
        if gap<minimum:
            minimum,best = gap,k
    # Second calculation on all cells for every possible tie, in displacement form.
    selected = []
    for bound,k in lower:
        if bound>1.01e-12:
            break
        i,j,a = spec[k]
        if np.max(abs(p[:,j]+a*(p[:,i]-p[:,j])-p[:,chosen]))<=1.e-12:
            selected.append(k)
    check(tied==selected,'Numerically ambiguous match')
    return sorted(tied),best,float(minimum)


def audit(root):
    check(__debug__ and inputs.sha(inputs.REPO/'docs/systems_cd4_duplicates_plan.md')==LOCK,'Plan changed')
    module = importlib.util.spec_from_file_location('audit894',inputs.checked(HISTORY/'verify.py',VERIFIER))
    verifier = importlib.util.module_from_spec(module)
    module.loader.exec_module(verifier)
    with gzip.open(inputs.checked(HISTORY/'scores/comparisons.json.gz',ORIGINAL)) as f:
        previous = json.load(f)
    names,banks = old.load_banks(HISTORY)
    labels,spec,groups = old.fields(names)
    check(labels==previous['labels'],'Invalid bank')
    target = previous['methods'].index('transfer894')
    half = labels.index('transfer894/linear+transfer894/tree')
    known = {}
    contrasts = {}
    for i,(site,(p,ends,_)) in enumerate(banks.items()):
        panel = np.load(inputs.checked(HISTORY/'scores'/(site+'.npy'),previous['files'][site]))
        tied,best,minimum = matches(p,spec,target)
        gap = np.abs((p[:,spec[half][0]]+p[:,spec[half][1]])/2.-p[:,target])
        known[site] = dict(duplicates=[labels[k] for k in tied],closest=labels[best],
                           gap=minimum,average_gap=float(gap.max()),changed=int((gap>1.e-12).sum()))
        fields = {k:(target,[j for j in groups[k][1] if j not in tied]) for k in ['full','separate']}
        fields['average'] = (target,[half])
        rows = prior.assess(panel,labels,fields,i)
        replay = verifier.checks(panel,labels,fields,i)
        # Compare absolute and relative statistics even if floating-point ties
        # straddle a rank boundary under different reductions.
        for k,r in rows.items():
            check(verifier.difference(r,replay[k])<1.e-9,'Paired check')
            if k!='average' and not tied:
                check(verifier.difference(r,previous['sites'][site][k])<1.e-10,'Changed result')
        contrasts[site] = rows
        print(site,len(tied),minimum,rows['full']['percent'],flush=True)
    report = dict(study=898,scores=ORIGINAL,plan=LOCK,sites=contrasts,checks=known,
                  sensitivity=old.decision(contrasts,('full','separate')))
    print(inputs.write(root/'audit.json',report),flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
