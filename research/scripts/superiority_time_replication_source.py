"""Align two newly held Paul assays and Stanford Pack recordings to the clock at forecast."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from review_paul_cdk2_activity import BLOCKS, SHEET, SOURCE_SHA


def summarize(trace,times,ages):
    readings=[]
    for h in ages:
        values=trace[(times > h-1+.00001)&(times <= h+.00001)]
        good=values[np.isfinite(values)]
        readings.append(np.median(good) if len(values)==5 and len(good)>=3 else np.nan)
    return np.array(readings)


def signature(trace,times,end):
    segment=trace[(times>=end-6-1e-6)&(times<=end+1e-6)]
    if len(segment)!=31:raise ValueError('Missing fingerprint acquisition frames')
    return hashlib.sha256(np.nan_to_num(segment,nan=-1e30).round(10).astype('<f8').tobytes()).hexdigest()


def paul_data(wb):
    specs=[('ed10',SHEET,0,1,9),('ed1d','Extended Data Fig. 1d',2,3,3),('ed1e','Extended Data Fig. 1e',0,1,4),
           ('ed1f','Extended Data Fig 1f',2,3,3),('fig5','Fig 5',1,3,16),('ed10c','Extended Data Fig. 10c',2,3,4)]
    for study,sheet,idcol,start,header in specs:
        rows=list(wb[sheet].values)
        times=np.asarray(rows[header][start:start+91],float)
        np.testing.assert_allclose(times,np.arange(91)/5)
        if study=='ed10': blocks=[(title,first-1) for title,(_,first) in BLOCKS.items()]
        else:
            starts=[i for i in range(header+1,len(rows)-198) if rows[i][idcol]==1 and rows[i+198][idcol]==199]
            blocks=[]
            for first in starts:
                if study in ('fig5','ed10c'):
                    title=next((str(rows[i][0]) for i in range(max(header+1,first-2),first+3)
                                 if isinstance(rows[i][0],str) and rows[i][0]!='Cell#'),None)
                elif study=='ed1e':
                    title=next(r[0] for r in reversed(rows[:first]) if isinstance(r[0],str) and
                               r[0]!='Time since treatment (hrs)' and not r[0].startswith('Panel'))
                else:title=rows[first][0]
                if not title:raise ValueError(f'No condition identity for {sheet} at row {first+1}')
                blocks.append((title,first))
        if not len(blocks)=={'ed10':4,'ed1d':4,'ed1e':5,'ed1f':3,'fig5':4,'ed10c':4}[study]:
            raise ValueError(f'Unexpected blocks in {sheet}: {blocks}')
        for title,first in blocks:
            arm=f'{study}/{title}'
            for i,row in enumerate(rows[first:first+200],1):
                if row[idcol] is None:continue
                if row[idcol]!=i:raise ValueError(f'Unexpected cell label in {arm}')
                yield study,f'{arm}/{i}',arm,times,np.asarray(row[start:start+91],float)


def pack_data(wb):
    for study,sheet in [('pack4c','Fig 4c'),('packs4d','Fig S4d')]:
        rows=list(wb[sheet].values)
        times=np.asarray(rows[0][2:],float)
        if not np.allclose(np.diff(times),.2):raise ValueError('Pack reporter cadence changed')
        arm=None
        for i,row in enumerate(rows,1):
            if isinstance(row[0],str):
                arm=study+'/'+row[0].strip().lower().replace('-','').replace(' ','')
            if i==1 or not any(isinstance(v,(int,float)) for v in row[2:]):continue
            yield study,f'{arm}/r{i}',arm,times,np.asarray(row[2:],float)


def extract(folder,paul,pack):
    if hashlib.sha256(paul.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Paul digest mismatch')
    p=load_workbook(paul,read_only=True,data_only=True)
    s=load_workbook(pack,read_only=True,data_only=True)
    all_paul=list(paul_data(p));all_pack=list(pack_data(s))
    p.close();s.close()
    counts={}
    for clock,ages,rows,held_studies in [('release',(2,4,6,9,12,15),all_paul,('fig5','ed10c')),
                    ('pulse',(8,10,12,15,18),[r for r in all_paul if r[0] not in ('fig5','ed10c')]+all_pack,('pack4c','packs4d'))]:
        partitions={k:[] for k in ('history',*held_studies)}
        known=set()
        for study,ident,arm,times,series in rows:
            summary=summarize(series,times,ages)
            if not np.isfinite(summary[:3]).all():continue
            source_key=clock+'/'+arm
            count=counts.setdefault(source_key,{'eligible':0,'duplicate':0})
            fp=signature(series,times,ages[2])
            if fp in known:
                count['duplicate']+=1;continue
            known.add(fp);count['eligible']+=1
            partitions[study if study in held_studies else 'history'].append((ident,arm,summary))
        for key,records in partitions.items():
            ids,g,xy=map(np.asarray,zip(*records))
            if key=='history':
                np.savez_compressed(folder/f'{clock}_multi_history.npz',ids=ids,groups=g,x=xy[:,:3],y=xy[:,3:])
            else:
                cal=np.zeros(len(ids),bool)
                for arm in np.unique(g):
                    eligible=sorted(np.flatnonzero(g==arm),key=lambda j:hashlib.sha256(ids[j].encode()).digest())
                    if len(eligible)<14:raise ValueError(f'Insufficient unique cells in {arm}')
                    cal[eligible[:12]]=True
                np.savez_compressed(folder/f'{key}_pilots.npz',ids=ids,groups=g,x=xy[:,:3],cal=cal)
                for name,mask in [('reference',cal),('outcomes',~cal)]:
                    np.savez_compressed(folder/f'{key}_{name}.npz',ids=ids[mask],groups=g[mask],y=xy[mask,3:])
    (folder/'replication_cohort.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('paul',type=Path)
    p.add_argument('pack',type=Path);a=p.parse_args();extract(a.folder,a.paul,a.pack)
