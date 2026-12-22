"""Form a source-only 16-hour atlas and retain the independent future receiver gate."""
from collections import defaultdict,Counter
import gzip
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from repeat_turnover_16h_atlas115 import interpolate,primary_order
from repeat_turnover_accession_audit import curated_index,resolve
from repeat_turnover_data import xml_rows
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry import ARCHIVE
from repeat_turnover_sparse_source import save_npz,save_json
from repeat_turnover_timed import summarize_genes

GROWING=('dalian','munich','dundee','madrid')
LABS=GROWING+('swiss','heidelberg','padova')


def canonical(name,index,genes):
    if name in genes:return name
    aliases=index[1].get(name.upper(),set())
    return next(iter(aliases)) if len(aliases)==1 else None


def munich(source,index,genes):
    cells=defaultdict(list);counts=Counter()
    for (peptide,rep,label,mode,acc,symbol,nterm,acetyl,phospho),v in xml_rows(source,'pSILAC-TMT',
             ['A','C','D','E','F','G','J','K','L'],['M','R','V'],2,lambda _:True):
        counts['source_rows']+=1
        if not (peptide and acc and symbol and all(str(i)=='0' for i in [nterm,acetyl,phospho])):continue
        if rep not in ('R1','R2','R3','R4') or mode not in ('Label loss','Label incorporation'):continue
        g,complete,isoform,_=resolve(acc,symbol,index,genes)
        if not (g and complete and isoform):continue
        try:empty,at16,full=map(float,v)
        except (ValueError,TypeError):continue
        if not 0<=at16<=1:continue
        if mode=='Label loss' and empty>full:old=at16
        elif mode=='Label incorporation' and full>empty:old=1-at16
        else:continue
        # Treat both isotope profiles and repeated spectra as views of one backbone.
        cells[g,rep,peptide].append(old);counts['accepted_rows']+=1
    dishes=defaultdict(list)
    for (g,r,_),values in cells.items():dishes[g,r].append(np.median(values))
    grouped=defaultdict(list)
    for (g,_),values in dishes.items():
        if len(values)>=2:grouped[g].append(np.median(values))
    counts.update(backbones=len(cells),gene_dishes=sum(len(p) for p in grouped.values()),genes=len(grouped))
    return {g:np.median(v) for g,v in grouped.items()},dict(counts)


def run(studies,repo):
    stage=studies/'2026-12-08-repeat-protein-16h-transfer';src=studies/'2026-12-07-repeat-turnover/source'
    post=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot'
    archive=post/'protein_accession_audit/human_reviewed.dat.gz';native=src/'41467_2021_27639_MOESM4_ESM.xlsx'
    if digest(native)!='a26bbde9c832ae4ed79255acb686ce1b3d0ee2a7a821424ec23d4cc9f3773f2c':raise ValueError('Different native Munich acquisition')
    with gzip.open(archive,'rt') as f:index=curated_index(f)
    genes=set().union(*index[2].values());origins={str(archive):digest(archive),str(native):digest(native)}
    cache=stage/'munich_measured16.npz';side=stage/'munich_measured16.json'
    if not side.is_file():
        measured,stats=munich(native,index,genes)
        save_npz(cache,dict(gene=np.array(sorted(measured)),old16=np.array([measured[g] for g in sorted(measured)])))
        save_json(side,dict(source=digest(native),reviewed=digest(archive),statistics=stats,output=digest(cache),
                            rule='Unmodified and current single-locus, two distinct backbones within a culture, then equal culture medians.'))
    stats=json.loads(side.read_text())
    if (stats['source'],stats['reviewed'],stats['output'])!=(digest(native),digest(archive),digest(cache)):raise ValueError('Changed historical Munich field')
    with np.load(cache) as b:measured=dict(zip(b['gene'],b['old16']))
    tables={};unknown={};counts={};membership=defaultdict(set)
    experiments={**ARCHIVE,'padova':('2026-12-07-repeat-turnover-multichemistry',7.5)}
    for site,(directory,hour) in experiments.items():
        local=studies/directory/(site+'_local.npz');late=studies/directory/(site+'_truth.npz')
        origins[str(local)]=digest(local);origins[str(late)]=digest(late)
        with np.load(local) as e,np.load(late) as t:panel=summarize_genes(e,hour,t)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);early=np.nanmedian(panel['early'],axis=1);last=np.nanmedian(panel['late_physical'],axis=1)
        geometric,linear=interpolate(early,last,hour);combined=defaultdict(list);reject=[]
        for i,k in enumerate(panel['gene']):
            g=canonical(str(k),index,genes)
            if not g:reject.append(k);continue
            if np.isfinite(geometric[i]):combined[g].append([geometric[i],linear[i]])
        tbl={g:np.median(v,axis=0) for g,v in combined.items()}
        if site=='munich':
            for g,num in measured.items():tbl[g]=np.array([num,tbl.get(g,[np.nan,np.nan])[1]])
        tables[site]=tbl;unknown[site]=sorted(set(map(str,reject)));counts[site]=len(tbl)
        lab='heidelberg' if site in ('bcell','monocyte') else site
        for g in tbl:membership[g].add(lab)
    eligible=sorted(g for g,l in membership.items() if len(l)>=3 and len(l&set(GROWING))>=2)
    if len(eligible)<1024:raise ValueError('Limited independent source coverage')
    raw=np.full((len(eligible),len(LABS),2),np.nan)
    for j,lab in enumerate(LABS):
        subset=['bcell','monocyte'] if lab=='heidelberg' else [lab]
        for i,g in enumerate(eligible):
            values=[tables[s][g] for s in subset if g in tables[s]]
            if values:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);raw[i,j]=np.nanmedian(values,axis=0)
    arrested=post/'protein_arrested_rate_development/human_rates.npz'
    if digest(arrested)!=json.loads(arrested.with_suffix('.json').read_text())['output']:raise ValueError('Changed arrested-cell prior')
    origins[str(arrested)]=digest(arrested)
    with np.load(arrested) as b:rates=dict(zip(b['ids'],b['rate']))
    packet=stage/'atlas.npz';save_npz(packet,dict(ids=np.array(eligible),labs=np.array(LABS),geometric=raw[:,:,0],linear=raw[:,:,1],
        munich_measured=np.array([measured.get(g,np.nan) for g in eligible]),arrested_hourly=np.array([rates.get(g,np.nan) for g in eligible]),
        primary=primary_order(np.array(eligible),1024)))
    exclusions=stage/'source_excluded_symbols.json';save_json(exclusions,unknown)
    out=dict(registered=digest(repo/'docs/repeat_turnover_16h_atlas115_plan.md'),code=digest(Path(__file__)),sources=origins,
        project=digest(packet),excluded=digest(exclusions),available_per_old_experiment=counts,full=len(eligible),primary=1024,
        exact_munich16=sum(g in measured for g in eligible),native_munich=stats,receiving_measurements_decoded=0)
    save_json(stage/'atlas.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('sources','native_munich')},indent=2))


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
