"""Count how much apparent rarity is due to the partition, using design columns only."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.growth1101 import ROOT,PARENT,checked,original,write,lock


def excluded(whole,source,receiving):
    # A plate containing a receiving pair may also hold every row of another pair.
    lost = whole[~whole.pair.isin(set(source.pair)|set(receiving.pair))]
    return dict(pairs=lost.pair.nunique(),records=len(lost))


def summarize(whole,seen):
    n = seen.groupby('pair').size()
    lines = seen.groupby('pair').line.nunique()
    total = whole.groupby('pair').size().loc[n.index]
    assert (total>=n).all()
    categories = dict(all=n>0,one_record=n==1,one_line=lines==1,
                      two_to_nineteen=(n>1)&(n<20),twenty_or_more=n>=20)
    rows = {}
    for key,mask in categories.items():
        full = total[mask]
        local = n[mask]
        rows[key] = dict(pairs=len(full),records=int(local.sum()),other_records=int((full-local).sum()),
            also_elsewhere=int((full>local).sum()),full_singletons=int((full==1).sum()),
            full_at_least_twenty=int((full>=20).sum()),full_median=float(full.median()) if len(full) else None)
    return rows


def run(root,pin):
    lock(root,'support',pin)
    proof = json.loads(checked(ROOT/'issued.json',PARENT).read_text())
    with np.load(checked(ROOT/'predictions.npz',proof['files']['predictions.npz'])) as f:
        ids = dict(source=f['development'],receiving=f['ids'])
    parent = original.base
    read = parent.release('nci_unmeasured_issued',parent.ROSTER,manifest='release.sha256')
    frames = [pd.read_pickle(read(k+'_masked.pkl'))[['site','center','line','pair','experiment','plate','newplate']]
              for k in ('FF','FG')]
    raw = pd.concat(frames,ignore_index=True)
    assert raw.center.is_unique
    selected = {k:raw[raw.center.isin(r)] for k,r in ids.items()}
    for k,r in ids.items():
        assert len(selected[k])==len(r)
    assert set(selected['source'].pair).isdisjoint(selected['receiving'].pair)
    assert selected['receiving'].newplate.all() and not selected['source'].newplate.any()
    sites = {}
    for site,whole in raw.groupby('site'):
        rows = {k:f[f.site==site] for k,f in selected.items()}
        assert len(whole)==len(rows['receiving'])+len(rows['source'])+proof['details'][site]['excluded']
        sites[site] = {k:summarize(whole,f) for k,f in rows.items()}
        removed = sum(x['all']['other_records'] for x in sites[site].values())
        lost = excluded(whole,rows['source'],rows['receiving'])
        sites[site]['fully_excluded'] = lost
        assert removed+lost['records']==proof['details'][site]['excluded']
    write(root/'support.json',dict(study=1101,post_hoc=True,parent=PARENT,lock=pin,sites=sites))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
