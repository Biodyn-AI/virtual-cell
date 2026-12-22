"""Study 746. Separate all six historical EGF RNA responses by whole chromosomes."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.systems_feedback_score import LATE, RNA, REPO, assay, digest, load_design
from scripts.systems_polymerase_controls import folds
from scripts.systems_promoters_issue import ATLAS, inventory, resources

PLAN = 'e2e0015c25f46bd842a678d8d9758d8aa71836295fc7276dffba78d73a537470'
CLOCKS = {
    'GSE69822':[15,40,90,180,300], 'GSE33538':[30,60,120], 'GSE53405':[20,40,60,120,240],
    'GSE152409':[1440,2880], 'GSE282654':[1440], 'GSE14987':[120],
}
CODE = ('scripts/systems_egf_folds.py','tests/test_systems_egf_folds.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_transfer_issue.py',
        'scripts/systems_feedback_score.py','scripts/systems_score.py',
        'scripts/systems_promoters_issue.py','scripts/systems_proteostasis_issue.py')


def align(genes, records, clocks):
    """Match exact coding symbols only and retain the original valid signed log ratios."""
    if len(set(genes))!=len(genes) or set(records)!=set(clocks):
        raise ValueError('Ambiguous coding roster or different assays')
    coding = {name:i for i,name in enumerate(genes)}
    curves = []
    for key,minutes in clocks.items():
        symbols, times, observed = records[key]
        if (len(set(symbols))!=len(symbols) or len(set(minutes))!=len(minutes)
                or not np.array_equal(times,minutes) or observed.shape!=(len(symbols),len(times))
                or np.isinf(observed).any()):
            raise ValueError('Ambiguous or invalid assay '+key)
        current = np.full((len(genes),len(minutes)),np.nan)
        for i,symbol in enumerate(symbols):
            if symbol in coding:
                current[coding[symbol]] = observed[i]
        curves.append(current)
    return np.column_stack(curves)


def partition(chrom,observations):
    """Remove all experiments and clocks together, even when different sources overlap."""
    groups = folds(chrom)
    if (set(groups)!=set(range(4)) or np.isinf(observations).any()
            or observations.shape!=(len(chrom),sum(map(len,CLOCKS.values())))):
        raise ValueError('Invalid chromosome groups or response axes')
    train = np.repeat(observations[None],4,axis=0)
    train[groups,np.arange(len(chrom))] = np.nan
    np.testing.assert_array_equal(np.isfinite(train).sum(0),3*np.isfinite(observations))
    return groups,train


def issue(dest):
    root,folder = dest.parent,dest/'issued'
    atlas = root/'2026-12-18-systems-atlas/issued'
    inputs = [(root/'2026-12-18-systems-egf-reference',RNA,list(CLOCKS)[:3]),
              (root/'2026-12-18-systems-late-reference',LATE,list(CLOCKS)[3:])]
    files = [f'train{k}.npz' for k in range(4)]+['assessment.npz']
    allowed = {dest/'plan.md',atlas/'issued.json',atlas/'metadata.npz',folder/'issued.json',
               *(folder/k for k in files)}
    for base,_,keys in inputs:
        allowed.update([base/'SHA256SUMS',base/'design.json',
                        *(base/'score_only'/(k+'.npz') for k in keys)])

    def restrict(event,args):
        if event=='open' and isinstance(args[0],(bytes,str)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(root) and path not in allowed:
                raise PermissionError('Unregistered analysis file')
    sys.addaudithook(restrict)
    resources()
    if digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_egf_folds_plan.md')!=PLAN:
        raise ValueError('Unexpected plan')
    code = {k:digest(REPO/k) for k in CODE}
    path = inventory(atlas,ATLAS,['metadata.npz'])['metadata.npz']
    with np.load(path) as source:
        genes,chrom = source['genes'],source['chromosome']
    if genes.shape!=(19301,) or genes.shape!=chrom.shape:
        raise ValueError('Wrong coding roster')
    records = {}
    for base,pin,keys in inputs:
        design,hashes = load_design(base,pin)
        if set(design)!=set(keys):
            raise ValueError('Unexpected historical series')
        for k in keys:
            records[k] = assay(base,k,design[k],hashes)
    observed = align(genes,records,CLOCKS)
    groups,train = partition(chrom,observed)
    pairs = [(name,t) for name,block in CLOCKS.items() for t in block]
    series,minutes = zip(*pairs,strict=True)
    metadata = dict(genes=genes,chromosome=chrom,fold=groups,series=series,minutes=minutes)
    receipt = dict(study=746,plan=PLAN,code=code,atlas=ATLAS,assays={'596':RNA,'602':LATE},
                   series=series,minutes=minutes,shape=observed.shape,files={})
    folder.mkdir()
    for k,name in enumerate(files):
        values = train[k] if k<4 else observed
        with (folder/name).open('xb') as f:
            np.savez_compressed(f,**metadata,log2_change=values)
        with np.load(folder/name) as f:
            saved = f['log2_change']
            use = groups!=k
            if not np.isnan(saved[~use]).all():
                raise ValueError('A held label survived')
            np.testing.assert_array_equal(saved[use],observed[use])
        receipt['files'][name] = digest(folder/name)
    if code!={k:digest(REPO/k) for k in CODE}:
        raise ValueError('Changed issuer')
    with (folder/'issued.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Issued',digest(folder/'issued.json'))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
