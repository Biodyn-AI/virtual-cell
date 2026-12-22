"""Measure registered Colorado 16-hour light fractions from paired native SILAC survey peaks."""
from collections import defaultdict
import base64
import gzip
import json
import re
import zlib

import xml.etree.ElementTree as etree
import numpy as np

K8=8.014199
R10=10.008269
TMT=229.162932


def isotope_pair(hit,charge):
    seq=hit.get('peptide','')
    if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+',seq) or seq.count('K')+seq.count('R')!=1 or seq[-1] not in 'KR':return None
    aa=seq[-1];delta=K8 if aa=='K' else R10
    base=128.094963 if aa=='K' else 156.101111
    masses=[float(v.get('mass')) for v in hit.findall('.//{*}mod_aminoacid_mass') if int(v.get('position'))==len(seq)]
    if len(masses)>1:return None
    observed=masses[0] if masses else base
    states=[heavy for heavy in (False,True) if any(abs(observed-(base+tags*TMT+heavy*delta))<.003 for tags in (0,1,2))]
    if len(states)!=1:return None
    light=(float(hit.get('calc_neutral_pep_mass'))-states[0]*delta)/charge+1.007276466621
    return light,light+delta/charge


def confidence_cutoff(scores):
    """Single PSM per spectrum, target/decoy competition across the complete source run."""
    counts=defaultdict(lambda:[0,0])
    for score,decoy in scores:counts[score][int(decoy)]+=1
    t=d=0;cut=None
    for s,(targets,decoys) in sorted(counts.items()):
        t+=targets;d+=decoys
        if t and (d+1)/t<=.01:cut=s
    return cut


def choose_windows(items):
    ordered=sorted(items);groups=[[ordered[0]]]
    for rt,expect in ordered[1:]:
        if rt-groups[-1][-1][0]>20 or rt-groups[-1][0][0]>90:groups.append([])
        groups[-1].append((rt,expect))
    best=min(groups,key=lambda g:(min(v[1] for v in g),-len(g),g[0][0]))
    return best[0][0]-10.,best[-1][0]+10.


def identities(psm,accessions,allowed):
    rows=[];scores=[]
    for _,e in etree.iterparse(psm,events=('end',)):
        if e.tag.rsplit('}',1)[-1]!='spectrum_query':continue
        hits=[h for h in e.findall('.//{*}search_hit') if h.get('hit_rank')=='1']
        if len(hits)==1:
            h=hits[0];partners=[h.get('protein','')]+[a.get('protein','') for a in h.findall('{*}alternative_protein')]
            decoys=[s.lower().startswith(('decoy_','rev_','reverse_')) for s in partners]
            where=[q.get('value') for q in h.findall('{*}search_score') if q.get('name')=='expect']
            if len(where)==1 and (all(decoys) or not any(decoys)):
                score=float(where[0]);scores.append((score,all(decoys)))
                charge=int(e.get('assumed_charge'));acc=[x.split('|')[1] for x in partners if x.startswith('sp|') and len(x.split('|'))>=3]
                if not any(decoys) and len(acc)==len(partners)==int(h.get('num_tot_proteins','1')) and charge in (2,3,4) and h.get('num_tol_term')=='2':
                    genes={accessions.get(a) for a in acc}
                    pair=isotope_pair(h,charge)
                    if len(genes)==1 and next(iter(genes)) in allowed and pair is not None:
                        key=(next(iter(genes)),h.get('peptide'),charge,round(pair[0],5),round(pair[1],5))
                        rows.append((key,float(e.get('retention_time_sec')),score))
        e.clear()
    cutoff=confidence_cutoff(scores);retained=defaultdict(list)
    if cutoff is not None:
        for key,rt,score in rows:
            if score<=cutoff:retained[key].append((rt,score))
    refs={k:choose_windows(v) for k,v in retained.items()}
    return refs,dict(top_psms=len(scores),decoys=sum(s for _,s in scores),cutoff=cutoff,peptide_charge_forms=len(refs))


def scans(stream):
    """Decode only native MS1 survey arrays, retaining file-like input for remote streaming."""
    for _,s in etree.iterparse(stream,events=('end',)):
        if s.tag.rsplit('}',1)[-1]!='spectrum':continue
        cv={c.get('accession'):c for c in s.findall('.//{*}cvParam')}
        if cv['MS:1000511'].get('value')=='1':
            clock=cv['MS:1000016'];unit=clock.get('unitName')
            if unit not in ('second','minute'):raise ValueError('Unknown scan clock')
            a={}
            for item in s.findall('.//{*}binaryDataArray'):
                fields={p.get('accession') for p in item.findall('.//{*}cvParam')}
                name='mz' if 'MS:1000514' in fields else 'intensity' if 'MS:1000515' in fields else None
                if name is None:continue
                dtype='<f8' if 'MS:1000523' in fields else '<f4' if 'MS:1000521' in fields else None
                if dtype is None or any(f in fields for f in ('MS:1002312','MS:1002313','MS:1002314')):raise ValueError('Unsupported native encoding')
                raw=base64.b64decode(item.findtext('{*}binary') or '')
                if 'MS:1000574' in fields:raw=zlib.decompress(raw)
                a[name]=np.frombuffer(raw,dtype=dtype)
            yield float(clock.get('value'))*(60 if unit=='minute' else 1),a['mz'],a['intensity']
        s.clear()


def riana_pairs(keys):
    return np.array([[k[-2],k[-2]+(8 if k[1][-1]=='K' else 10)*1.001/k[2]] for k in keys])


def integrate_pairs(left,right,masses,surveys,halfwidth_ppm=25.):
    n=len(left);areas=np.zeros((n,2));previous=areas.copy();seen=np.zeros(n,dtype=int);last=np.full(n,np.nan);clock=-np.inf
    for stamp,mz,intensity in surveys:
        if stamp<clock or len(mz)!=len(intensity) or np.any(np.diff(mz)<0):raise ValueError('Unsorted physical survey')
        clock=stamp;rows=np.flatnonzero((left<=stamp)&(stamp<=right))
        if not len(rows):continue
        ranges=masses[rows];ppm=np.broadcast_to(halfwidth_ppm,n)[rows,None]*1e-6
        lo=np.searchsorted(mz,ranges*(1-ppm));hi=np.searchsorted(mz,ranges*(1+ppm),side='right')
        cs=np.r_[0,np.cumsum(intensity,dtype='float64')];values=cs[hi]-cs[lo]
        dt=np.where(np.isfinite(last[rows]),stamp-last[rows],0.)
        areas[rows]+=.5*(values+previous[rows])*dt[:,None]
        seen[rows]+=(values>0).all(1);last[rows]=stamp;previous[rows]=values
    return areas,seen


def measure_file(psm,ms,accession_map,eligible,compressed):
    refs,summary=identities(psm,accession_map,set(eligible));keys=sorted(refs);banks=[defaultdict(list),defaultdict(list)]
    if keys:
        left,right=np.asarray([refs[k] for k in keys]).T
        pair=np.array([k[-2:] for k in keys]);n=len(keys)
        # Compare instrument windows on the very same physical scans in one pass.
        masses=np.vstack([pair,riana_pairs(keys)]);widths=np.repeat([25.,12.5],n)
        areas,seen=integrate_pairs(np.tile(left,2),np.tile(right,2),masses,
            scans(gzip.GzipFile(fileobj=ms) if compressed else ms),widths)
        for bank,rows in zip(banks,(slice(0,n),slice(n,2*n))):
            a=areas[rows];keep=(seen[rows]>=3)&(a>0).all(1)&np.isfinite(a).all(1)
            for i in np.flatnonzero(keep):
                key=keys[i];bank[key[:2]].append(a[i,0]/a[i].sum())
    output={}
    for prefix,backbones in zip(('','riana_'),banks):
        summary[prefix+'independent_backbones']=len(backbones)
        output.update({prefix+'gene':np.array([k[0] for k in backbones],dtype=str),
            prefix+'sequence':np.array([k[1] for k in backbones],dtype=str),
            prefix+'old_fraction':np.array([np.median(v) for v in backbones.values()])})
    output['meta']=np.array(json.dumps(summary))
    return output
