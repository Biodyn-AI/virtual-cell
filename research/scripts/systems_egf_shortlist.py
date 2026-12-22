"""Evaluate the practical yield of fixed RNA shortlists on historical experiments."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_egf_rank_test as old
from scripts import systems_egf_transfer_ranks as transfer
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_source_field import compare, contenders

PLAN = 'f5bf04cd6bd0cc02dc4ad653edbab977e04329b403c3e527c8cadbaf60afdce7'
ISSUED = '52ab32893dce9e555c8898580956d6927c75f992c44901f3c9f44d6cccb9bf8d'
TRANSFER = '9e8f775bfc7eb7192d8a79ef4e56bd8a468cf881116a86577e18f1cf6b052b5d'
NOMINEE = old.NOMINEE


def field():
    names,spec,_ = transfer.field()
    g = contenders(transfer.NAMES,spec,len(old.LABELS),transfer.CONTROLS,[NOMINEE])[NOMINEE]
    g['unrestricted'] = np.arange(1,len(names))
    g['random'] = np.array([len(names)])
    return names+['random_direction'],spec,g


def selection(x,k):
    if x.ndim!=2 or not 1<=k<=x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Invalid quota or observations')
    mag = abs(x)
    boundary = np.partition(mag,-k,axis=1)[:,[-k]]
    above,ties = mag>boundary,mag==boundary
    share = (k-above.sum(1))/ties.sum(1)
    return above+ties*share[:,None]


def block(y,p):
    k = (len(y)+19)//20
    chosen = selection(p,k)
    truth = selection(y[None],k)[0]
    np.testing.assert_allclose(chosen.sum(1),k,atol=1.e-10)
    right = (np.sign(p)==np.sign(y))&(y!=0)
    hits = chosen*right*truth
    chance = truth*(y!=0)*k/(2.*len(y))
    losses = np.column_stack((truth[:,None]-hits.T,truth-chance))
    notes = dict(genes=len(y),quota=k,signed=float(hits[0].sum()),chance=float(chance.sum()),
                 unsigned=float(chosen[0]@truth),direction=float(chosen[0]@right[0]))
    return losses,truth,notes


def forecasts(root):
    folder = root/'2026-12-19-systems-egf-transfer-ranks'
    info = folder/'comparisons.json.gz'
    if digest(info)!=TRANSFER:
        raise ValueError('Changed transfer scores')
    earlier = json.loads(gzip.decompress(info.read_bytes()))
    if earlier['prior']!=ISSUED or earlier['names']!=transfer.NAMES:
        raise ValueError('Unexpected forecast bank')
    source = root/'2026-12-19-systems-egf-rank/issued'
    with np.load(inventory(source,ISSUED,['predictions.npz'])['predictions.npz']) as f:
        fold = f['fold']
    fresh = np.full((len(transfer.NEW),len(fold),3),np.nan)
    for k,item in enumerate(earlier['receipts']):
        receipt = folder/f'fold{k}.json'
        path = folder/f'transfer{k}.npz'
        if digest(receipt)!=item or json.loads(receipt.read_bytes())['file']!=digest(path):
            raise ValueError('Incorrect transfer fold')
        with np.load(path) as f:
            np.testing.assert_equal(f['ids'],np.flatnonzero(fold==k))
            np.testing.assert_equal(f['names'],transfer.NEW)
            fresh[:,f['ids']] = f['pred']
    y,base,chrom,_ = old.inputs(root,ISSUED)
    return y,np.concatenate((base,fresh)),chrom,fold


def evaluate(dest):
    if digest(REPO/'docs/repeat_systems_egf_shortlist_plan.md')!=PLAN:
        raise ValueError('Changed plan')
    resources()
    names,spec,groups = field()
    y,p,chrom,fold = forecasts(dest.parent)
    records = {}
    totals = np.zeros((3,len(y),len(names)))
    target = np.zeros_like(y)
    for j,key in enumerate(old.SERIES):
        notes = []
        for k in range(4):
            keep = (fold==k)&np.isfinite(y[:,j])
            subset = p[:,keep,j]
            bank = np.stack([w*subset[a]+(1-w)*subset[b] for a,b,w in spec])
            totals[j,keep],target[keep,j],values = block(y[keep,j],bank)
            notes.append(values)
        records[key] = dict(folds=notes,total={v:sum(r[v] for r in notes) for v in notes[0]})
    panels,summary = {},[]
    for key,cols in old.PANELS.items():
        roster = sorted(set(chrom[np.isfinite(y[:,cols]).any(1)].tolist()))
        v = np.stack([totals[cols][:,chrom==c].sum(1) for c in roster],axis=1)
        n = np.stack([target[chrom==c][:,cols].sum(0) for c in roster],axis=1)
        # Blocks with no selected positives have zero numerator and denominator.
        # Keep them in the matched resamples and reject undefined draws.
        assert (n.sum(1)>0).all()
        file = dest/(key+'.npz')
        with file.open('xb') as f:
            np.savez_compressed(f,values=v,counts=n,chromosome=roster)
        panel = panels[key] = dict(runs={},totals=digest(file),chromosomes=roster,
                        signed_recall=dict(zip(names,(1.-old.points(v,n)).tolist(),strict=True)))
        for draws in old.DRAWS:
            rows = compare(v,n,names,len(transfer.NAMES),{NOMINEE:groups},draws,637)[NOMINEE]
            panel['runs'][str(draws)] = rows
            for record in rows:
                line = dict(endpoint=key,**record)
                line['omission_min'] = min(line.pop('omissions'))
                summary.append(line)
    entry = dict(study=863,plan=PLAN,issued=ISSUED,transfer=TRANSFER,seed=637,
                 source=old.stamp(),records=records,panels=panels,decisions=old.decisions(panels),
                 summary=old.save_table(dest/'summary.csv',summary))
    path = dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(entry,allow_nan=False).encode(),mtime=0))
    print(digest(path))


if __name__=='__main__':
    evaluate(Path(sys.argv[1]).resolve())
