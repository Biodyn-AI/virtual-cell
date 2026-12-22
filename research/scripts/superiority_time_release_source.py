"""Recover additional quiescence-release panels from the authors' workbook."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from multitask_time_source import measurements
from review_paul_cdk2_activity import BLOCKS, SHEET, SOURCE_SHA


def prepare(workbook, folder):
    if hashlib.sha256(workbook.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Workbook hash changed')
    book=load_workbook(workbook,read_only=True,data_only=True)
    protocols=[('ed10',SHEET,0,9),('ed1d','Extended Data Fig. 1d',2,3),
               ('ed1e','Extended Data Fig. 1e',0,4),('ed1f','Extended Data Fig 1f',2,3)]
    known=set()
    counts={}
    for assay,sheet,idcol,header in protocols:
        rows=list(book[sheet].values)
        hours=np.array(rows[header][idcol+1:idcol+77],float)
        np.testing.assert_allclose(hours,np.arange(76)/5)
        if assay=='ed10': blocks=[(title,first-1) for title,(_,first) in BLOCKS.items()]
        else:
            starts=[i for i,r in enumerate(rows) if isinstance(r[idcol],(float,int)) and r[idcol]==1
                    and i+198<len(rows) and rows[i+198][idcol]==199]
            blocks=[]
            for first in starts:
                if assay=='ed1e':
                    title=next(r[0] for r in reversed(rows[:first]) if isinstance(r[0],str) and
                               r[0]!='Time since treatment (hrs)' and not r[0].startswith('Panel'))
                else:title=rows[first][0]
                blocks.append((title,first))
        if len(blocks)!={'ed10':4,'ed1d':4,'ed1e':5,'ed1f':3}[assay]:
            raise ValueError(f'Unexpected blocks in {assay}: {blocks}')
        recordings=[]
        for title,first in blocks:
            arm=f'{assay}/{title}'
            kept=0;duplicates=0
            cohort=[]
            for n,row in enumerate(rows[first:first+200],1):
                if row[idcol] is None:continue
                if row[idcol]!=n:raise ValueError(f'Invalid ID in {arm}')
                series=np.array(row[idcol+1:idcol+77],float)
                values=measurements(series,5)
                if not np.isfinite(values[:3]).all():continue
                prefix=np.nan_to_num(series[:31],nan=-1e30).round(10).astype('<f8')
                fingerprint=hashlib.sha256(prefix.tobytes()).hexdigest()
                if fingerprint in known:
                    duplicates+=1;continue
                known.add(fingerprint)
                ident=f'{arm}/{n}'
                cohort.append((ident,arm,values))
                kept+=1
            cohort.sort(key=lambda t:hashlib.sha256(t[0].encode()).digest())
            recordings.extend([(i,g,x,idx<12) for idx,(i,g,x) in enumerate(cohort)])
            counts[arm]={'eligible_unique':kept,'duplicates_removed':duplicates}
        ids,g,xy,cal=map(np.array,zip(*recordings))
        if assay=='ed10':
            np.savez_compressed(folder/'release_history.npz',ids=ids,groups=g,x=xy[:,:3],y=xy[:,3:])
        else:
            np.savez_compressed(folder/f'{assay}_pilots.npz',ids=ids,groups=g,x=xy[:,:3],cal=cal)
            for name,mask in [('reference',cal),('outcomes',~cal)]:
                np.savez_compressed(folder/f'{assay}_{name}.npz',ids=ids[mask],groups=g[mask],y=xy[mask,3:])
    book.close()
    (folder/'release_cohort.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workbook',type=Path);p.add_argument('folder',type=Path)
    a=p.parse_args();prepare(a.workbook,a.folder)
