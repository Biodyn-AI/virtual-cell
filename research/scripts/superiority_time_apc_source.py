"""Read the matched raw APC/C degron figures and hold out complete experimental panels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from review_paul_cdk2_activity import SOURCE_SHA
from superiority_time_replication_source import summarize,signature


def extract(workbook,folder):
    if hashlib.sha256(workbook.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Paul source digest changed')
    book=load_workbook(workbook,read_only=True,data_only=True)
    spec=[('apc2c','Fig. 2c',4,2,4),('apc3f','Extended Fig. 3f',2,1,5),('apc3h','Extended Fig. 3h',2,1,5),
          ('apc3j','Extended Fig. 3g,i,j',7,1,4),('apc3l','Extended Fig. 3l',2,1,5),('apc5m','Extended data Fig. 5',30,2,5)]
    known=set();parts={'history':[]};counts={}
    for pos,(panel,sheet,header,idcol,num_arms) in enumerate(spec):
        rows=list(book[sheet].values)
        times=np.asarray(rows[header][idcol+1:idcol+62],float)
        np.testing.assert_allclose(times,np.arange(61)/5)
        starts=[i for i in range(header+1,len(rows)-5) if rows[i][idcol]==1 and rows[i+5][idcol]==6]
        if len(starts)!=num_arms:raise ValueError(f'Unrecognized blocks in {panel} {starts}')
        partition='history' if pos<3 else panel
        for first in starts:
            title=next((str(rows[i][idcol-1]) for i in (first,first+1) if rows[i][idcol-1] and rows[i][idcol-1]!='Cell #'),None)
            if not title:raise ValueError(f'Unrecognized arm at row {first+1} {panel}')
            arm=f'{panel}/{title}';counts[arm]={'eligible':0,'duplicate':0,'recorded':0}
            index=first
            while index<len(rows) and rows[index][idcol]==index-first+1:
                row=rows[index]
                counts[arm]['recorded']+=1
                trace=np.asarray(row[idcol+1:idcol+62],float)
                xy=summarize(trace,times,(2,4,6,9,12))
                if np.isfinite(xy[:3]).all():
                    fp=signature(trace,times,6)
                    if fp in known:counts[arm]['duplicate']+=1
                    else:
                        known.add(fp);counts[arm]['eligible']+=1
                        parts.setdefault(partition,[]).append((f'{arm}/{int(row[idcol])}',arm,xy))
                index+=1
    book.close()
    for part,rows in parts.items():
        ids,arms,xy=map(np.asarray,zip(*rows))
        if part=='history':
            np.savez_compressed(folder/'apc_multi_history.npz',ids=ids,groups=arms,x=xy[:,:3],y=xy[:,3:])
        else:
            cal=np.zeros(len(ids),bool)
            for arm in np.unique(arms):
                order=sorted(np.flatnonzero(arms==arm),key=lambda j:hashlib.sha256(ids[j].encode()).digest())
                if len(order)<14:raise ValueError('Insufficient unique cells '+arm)
                cal[order[:12]]=True
            np.savez_compressed(folder/f'{part}_pilots.npz',ids=ids,groups=arms,x=xy[:,:3],cal=cal)
            for key,mask in [('reference',cal),('outcomes',~cal)]:
                np.savez_compressed(folder/f'{part}_{key}.npz',ids=ids[mask],groups=arms[mask],y=xy[mask,3:])
    (folder/'apc_cohort.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workbook',type=Path);parser.add_argument('folder',type=Path)
    a=parser.parse_args();extract(a.workbook,a.folder)
