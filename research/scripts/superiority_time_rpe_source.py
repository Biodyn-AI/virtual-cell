"""Extract causal, G1/S-aligned receiving windows from the Barr single-cell reporter panels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook


def features(times,values):
    forecast=[]
    for end in (0,120,240,420,600):
        window=values[(times>end-60)&(times<=end)]
        finite=window[np.isfinite(window)]
        forecast.append(np.median(finite) if len(finite)>=3 else np.nan)
    return np.array(forecast)


def extract(workbook,folder):
    w=load_workbook(workbook,read_only=True,data_only=True)
    spec={'rpegeminin':['edfig3.c'],'rpepip':['fig3.c'],'rpecdc6':['fig2.e'],
          'rpep21':['fig3.d','fig3.e'],'rpecdc25a':['fig4.c','edfig6.g']}
    counts={}
    for assay,sheets in spec.items():
        seen=set();rows=[]
        for sheet in sheets:
            top,header,*observations=w[sheet].values
            starts=[j for j,h in enumerate(header[:-1]) if isinstance(h,str) and h.startswith('Time G1-S') and header[j+1]=='Track ID']
            if len(starts)!=2:raise ValueError('Unrecognized track columns '+sheet)
            for j in starts:
                condition=str(top[j]).strip().lower().replace('\xa0',' ').replace(' ','')
                tracks={}
                for row in observations:
                    if not isinstance(row[j],(int,float)) or not isinstance(row[j+1],(int,float)):continue
                    ident=int(row[j+1])
                    tracks.setdefault(ident,[]).append((float(row[j]),float(row[j+2]) if row[j+2] is not None else np.nan))
                for ident,trace in tracks.items():
                    t,x=np.array(sorted(trace)).T
                    if len(np.unique(t))!=len(t):raise ValueError(f'Time collision in {assay}/{condition}/{ident}')
                    f=features(t,x)
                    if not np.isfinite(f[:3]).all():continue
                    early=(t>=-50)&(t<=240)
                    fingerprint=hashlib.sha256(np.column_stack((t[early],np.nan_to_num(x[early],nan=-1e30))).astype('<f8').tobytes()).hexdigest()
                    key=assay+'/'+condition
                    c=counts.setdefault(key,{'eligible':0,'duplicate':0})
                    if fingerprint in seen:c['duplicate']+=1;continue
                    seen.add(fingerprint);c['eligible']+=1
                    rows.append((key+'/'+str(ident),key,f))
        ids,arms,xy=map(np.asarray,zip(*rows))
        if len(set(ids))!=len(ids):raise ValueError('Ambiguous physical track labels '+assay)
        keep=np.zeros(len(ids),bool);cal=np.zeros(len(ids),bool)
        for arm in np.unique(arms):
            where=np.flatnonzero(arms==arm)
            if len(where)<14:continue
            keep[where]=True
            order=sorted(where,key=lambda i:hashlib.sha256('/'.join(ids[i].split('/')[1:]).encode()).digest())
            cal[order[:12]]=True
        ids,arms,xy,cal=ids[keep],arms[keep],xy[keep],cal[keep]
        np.savez_compressed(folder/f'{assay}_pilots.npz',ids=ids,groups=arms,x=xy[:,:3],cal=cal)
        for label,mask in [('reference',cal),('outcomes',~cal)]:
            np.savez_compressed(folder/f'{assay}_{label}.npz',ids=ids[mask],groups=arms[mask],y=xy[mask,3:])
    w.close()
    (folder/'rpe_cohort.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workbook',type=Path);parser.add_argument('folder',type=Path)
    a=parser.parse_args();extract(a.workbook,a.folder)
