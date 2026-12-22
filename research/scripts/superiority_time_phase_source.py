"""Audit duplicate RPE1 reporter tracks before splitting calibration and new experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from openpyxl import load_workbook
from superiority_time_rpe_source import features


def signatures(t,x):
    seen=(t>=-50)&(t<=240)
    t,x=t[seen],x[seen]
    normalized=(x-np.nanmedian(x))/max(np.nanstd(x),1e-8)
    def digest(v):return hashlib.sha256(np.column_stack((t,np.nan_to_num(v,nan=-1e30))).astype('<f8').tobytes()).hexdigest()
    return digest(x),digest(normalized.round(8))


def extract(workbook,folder):
    w=load_workbook(workbook,read_only=True,data_only=True)
    spec={'phase_cdk2':(['fig2.b'],['edfig3.b']),'phase_p21':(['fig3.d','fig3.e'],['edfig4.c','edfig4.d']),
          'phase_cdc25a':(['fig4.c','edfig6.g'],['edfig10.a'])}
    counts={};history=[]
    for panel,(source,test) in spec.items():
        seen=set();affine=set();receiving=[]
        for sheet in source+test:
            top,header,*observations=w[sheet].values
            starts=[j for j,h in enumerate(header[:-1]) if isinstance(h,str) and h.startswith('Time G1-S') and header[j+1]=='Track ID']
            for j in starts:
                condition=str(top[j]).strip().lower().replace('\xa0',' ').replace(' ','');g=panel+'/'+condition
                k=sheet+'/'+g;counts[k]={'eligible':0,'raw_duplicate':0,'affine_duplicate':0,'retained':0}
                tracks={}
                for row in observations:
                    if isinstance(row[j],(int,float)) and isinstance(row[j+1],(int,float)):
                        tracks.setdefault(int(row[j+1]),[]).append((float(row[j]),float(row[j+2]) if row[j+2] is not None else np.nan))
                for idx,trace in tracks.items():
                    t,x=np.array(sorted(trace)).T
                    if len(set(t))!=len(t):raise ValueError('Repeated acquisition time '+k)
                    f=features(t,x)
                    if not np.isfinite(f[:3]).all():continue
                    counts[k]['eligible']+=1
                    raw,relative=signatures(t,x)
                    if raw in seen:counts[k]['raw_duplicate']+=1;continue
                    if relative in affine:counts[k]['affine_duplicate']+=1;continue
                    seen.add(raw);affine.add(relative);counts[k]['retained']+=1
                    record=(f'{sheet}/{g}/{idx}',g,f)
                    (history if sheet in source else receiving).append(record)
        ids,groups,xy=map(np.asarray,zip(*receiving))
        cal=np.zeros(len(ids),bool);keep=np.zeros(len(ids),bool)
        for arm in np.unique(groups):
            group=np.flatnonzero(groups==arm)
            if len(group)<8:continue
            keep[group]=True
            order=sorted(group,key=lambda i:hashlib.sha256(ids[i].encode()).digest())
            cal[order[:6]]=True
        ids,groups,xy,cal=ids[keep],groups[keep],xy[keep],cal[keep]
        np.savez_compressed(folder/f'{panel}_pilots.npz',ids=ids,groups=groups,x=xy[:,:3],cal=cal)
        for label,mask in [('reference',cal),('outcomes',~cal)]:
            np.savez_compressed(folder/f'{panel}_{label}.npz',ids=ids[mask],groups=groups[mask],y=xy[mask,3:])
    ids,groups,xy=map(np.asarray,zip(*history))
    np.savez_compressed(folder/'phase_history.npz',ids=ids,groups=groups,x=xy[:,:3],y=xy[:,3:])
    (folder/'phase_overlap.json').write_text(json.dumps(counts,indent=2)+'\n')
    w.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workbook',type=Path);parser.add_argument('folder',type=Path)
    a=parser.parse_args();extract(a.workbook,a.folder)
