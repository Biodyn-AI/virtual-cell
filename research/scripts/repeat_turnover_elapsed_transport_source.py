"""Reconstruct registered timecourses and persist early and formerly exposed later values separately."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import warnings

import numpy as np

from repeat_turnover_accession_audit import curated_index, resolve
from repeat_turnover_data import xml_rows
from repeat_turnover_external_data import digest
from repeat_turnover_landmark_source import zurich_measure


def munich(root,genes):
    native=root.parent/'2026-12-07-repeat-turnover/source/41467_2021_27639_MOESM4_ESM.xlsx'
    if digest(native)!='a26bbde9c832ae4ed79255acb686ce1b3d0ee2a7a821424ec23d4cc9f3773f2c':raise ValueError(native)
    registry=root.parent/'2026-12-07-repeat-tabdpt-gpu/post_reboot/protein_accession_audit/human_reviewed.dat.gz'
    with gzip.open(registry,'rt') as f:index=curated_index(f)
    enrolled=set(genes);backbones=defaultdict(list)
    for (peptide,rep,mode,accession,symbol,nterm,acetyl,phospho),v in xml_rows(native,'pSILAC-TMT',['A','C','E','F','G','J','K','L'],['M','O','Q','S','V'],2,lambda _:True):
        if not (peptide and accession and symbol and all(str(i)=='0' for i in (nterm,acetyl,phospho))):continue
        if rep not in ('R1','R2','R3','R4') or mode not in ('Label loss','Label incorporation'):continue
        g,complete,isoform,_=resolve(accession,symbol,index,enrolled)
        if not(g and complete and isoform):continue
        try:empty,full=float(v[0]),float(v[-1])
        except (ValueError,TypeError):continue
        if not ((mode=='Label loss' and empty>full) or (mode=='Label incorporation' and full>empty)):continue
        clocks=[]
        for item in v[1:-1]:
            try:value=float(item)
            except (ValueError,TypeError):value=np.nan
            clocks.append((value if mode=='Label loss' else 1-value) if 0<=value<=1 else np.nan)
        backbones[g,rep,peptide].append(clocks)
    by_gene=defaultdict(list)
    for (g,rep,seq),values in backbones.items():by_gene[g,rep].append(np.nanmedian(values,axis=0))
    cultures=['R1','R2','R3','R4'];measured=np.full((len(genes),len(cultures),3),np.nan)
    for i,g in enumerate(genes):
        for j,culture in enumerate(cultures):
            seqs=by_gene.get((g,culture),[])
            if seqs:
                signal=np.array(seqs);measured[i,j]=np.where(np.isfinite(signal).sum(0)>=2,np.nanmedian(signal,axis=0),np.nan)
    return measured,cultures,[3,10,24],dict(native=digest(native),reviewed=digest(registry),backbones=len(backbones))


def zurich(root,genes):
    hours=[4,14,24]
    frames=zurich_measure(root,hours,set(genes));strict=frames.loc[frames.strict]
    measured=np.full((len(genes),6,3),np.nan);cultures=[]
    for arm in range(2):
        for rep in range(3):
            cultures.append(f'arm{arm}_rep{rep+1}')
            for i,h in enumerate(hours):
                series=strict.loc[(strict.arm==arm)&(strict.rep==rep)&(strict.hour==h)].groupby('gene').old.median()
                measured[:,len(cultures)-1,i]=series.reindex(genes).to_numpy()
    source=json.loads((root.parent/'2026-12-07-repeat-turnover-prospects/PXD004880/native_source.json').read_text())
    return measured,cultures,hours,source


def run(root,site):
    with np.load(root.parent/'2026-12-08-repeat-fibroblast-protein132/forecasts.npz') as b:genes=b['ids']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);m,cultures,hours,source={'munich':munich,'zurich':zurich}[site](root,genes)
    out={}
    for folder,clock,values in [('early',hours[:2],m[:,:,:2]),('held',hours[-1:],m[:,:,2:])]:
        path=root/folder/(site+'.npz');np.savez_compressed(path,genes=genes,cultures=cultures,hours=clock,values=values);out[folder]=digest(path)
    (root/(site+'_sources.json')).write_text(json.dumps(dict(source=source,files=out,counts=np.isfinite(m).sum(0).tolist()),indent=2)+'\n')
    print(site,np.isfinite(m).sum(0).tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('site',choices=('munich','zurich'))
    a=p.parse_args();run(a.root,a.site)
