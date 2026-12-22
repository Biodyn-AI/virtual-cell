"""Measure intervening ERK reporter activity in the previously unused timed-PD Ram wells."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import warnings
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from forecast_ram_nuclear_myc import ROOT,parse_treatment
from score_ram_nuclear_myc import METADATA,STRUCTURE,TAG

ERK_SHA='86459c2beaf6515ed32e760bdd7d1c16b4593eebea1c509b1cc0e1b603bf44e0'
PAIRS='8353dad6676f191a7e34fbadf1600435646aec8795496b26a970686ef5acef22'
PLAN=ROOT/'docs/RAM_TIMED_PD_EKAR_PLAN.md'


def windows(hours):
    if hours==1:
        return {'pre':(-5,-1),'early':(1,4),'late':(6,9)}
    intervals={'pre':(-5,-1),'early':(2,8),'middle':(12,18)}
    if hours==4:
        intervals['third']=(22,28)
        intervals['late']=(32,38)
    elif hours==2:
        intervals['late']=(12,18)
    else:
        raise ValueError('Unexpected inhibitor interval')
    return intervals


def pooled_window_summary(vectors,hours,shift):
    # Columns are 0-based in memory. The protocol uses the published 1-based frame ordinals.
    onset=190-10*hours+shift
    def block(low,high):
        return vectors[:,onset+low-1:onset+high]
    means={}
    available=np.ones(len(vectors),dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for name,(low,high) in windows(hours).items():
            cells=block(low,high)
            available &= np.isfinite(cells).sum(axis=1)>=3
            means[name]=np.nanmedian(cells,axis=1)
        pre=block(-5,-1)
        mad=np.nanmedian(np.abs(pre-means['pre'][:,None]),axis=1)
    scores={name:values.copy() for name,values in means.items()}
    scores['early_pre']=means['early']-means['pre']
    scores['late_early']=means['late']-means['early']
    if hours==4:
        scores['late_mid']=means['late']-means['middle']
        target=(means['pre']+means['early'])/2
        search=block(21,39)
        enough=np.isfinite(search).sum(axis=1)>=10
        above=search>=target[:,None]
        pulse=(above[:,:-2]&above[:,1:-1]&above[:,2:]).any(axis=1)
        for factor in (0,2,3):
            eligible=available&enough&((means['pre']-means['early'])>factor*mad)
            scores[f'excursion_{factor}']=np.where(eligible,pulse.astype(float),np.nan)
    return available,scores


def cell_summary(vector,hours,shift):
    """Scalar projection of the same calculation for checking individual pulse classifications."""
    available,scores=pooled_window_summary(np.asarray(vector)[None,:],hours,shift)
    if not available[0]:
        return None
    return {name:(None if not np.isfinite(row[0]) else bool(row[0]) if name.startswith('excursion') else float(row[0]))
            for name,row in scores.items()}


def frames(cache):
    from read_ram_benchmark_v1 import CORE,MetadataRows,_parse_member,sha
    tx,signal,structure=(cache/name for name in ('df_tx_MCF10A.xlsx','df_erk_MCF10A.xlsx','structural_metadata.json'))
    if (sha(tx),sha(signal),sha(structure))!=(METADATA,ERK_SHA,STRUCTURE):
        raise ValueError('Frozen source workbook or metadata changed')
    census=json.loads(structure.read_bytes())
    with zipfile.ZipFile(tx) as z:
        strings=CORE.SharedStrings()
        _parse_member(z,'xl/sharedStrings.xml',strings,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        meta=MetadataRows(strings.values)
        _parse_member(z,census['tx']['sheet_path'],meta,CORE.LIMITS['metadata_XML_bytes'],lambda:None)
        summary=meta.finish()
        if any(summary[k]!=census['tx'][k] for k in ('groups','data_rows','row_ID_SHA256','ordered_tx_metadata_SHA256')):
            raise ValueError('Treatment row census mismatch')
    well_rows=defaultdict(list)
    for i,(day,well,label) in enumerate(meta.row_map):
        parsed=parse_treatment(label)
        if parsed and parsed[0]>0 and parsed[1]==16:
            well_rows[day,well,label].append(i)
    selected={idx for members in well_rows.values() for idx in members}
    matrix=np.full((len(meta.row_map),190),np.nan,dtype=np.float64)
    column_names={}
    for i in range(144,191):
        k=i; name=''
        while k:
            k,rem=divmod(k-1,26); name=chr(65+rem)+name
        column_names[name]=i-1
    with zipfile.ZipFile(signal) as z:
        shared=ET.fromstring(z.read('xl/sharedStrings.xml')).findall(TAG+'si')
        with z.open('xl/worksheets/sheet1.xml') as fh:
            n=0
            for _,row in ET.iterparse(fh,events=['end']):
                if row.tag!=TAG+'row':
                    continue
                n+=1
                if row.get('r')!=str(n):
                    raise ValueError('Noncontiguous reporter row sequence')
                if n==1:
                    names=[''.join(shared[int(c.findtext(TAG+'v'))].itertext()) for c in row]
                    if names!=census['erk']['headers']:
                        raise ValueError('Reporter frame labels changed')
                elif n-2 in selected:
                    for c in row:
                        location=c.get('r')
                        column=location.rstrip('0123456789')
                        if column not in column_names:
                            continue
                        if location!=column+str(n) or c.find(TAG+'f') is not None:
                            raise ValueError('Ambiguous numeric reporter coordinate')
                        text=c.findtext(TAG+'v')
                        if text:
                            if c.get('t','n')!='n':
                                raise ValueError('Non-numeric reporter value')
                            v=float(text)
                            if not np.isfinite(v):
                                raise ValueError('Nonfinite reporter observation')
                            matrix[n-2,column_names[column]]=v
                row.clear()
        if n!=len(meta.row_map)+1:
            raise ValueError('Reporter-to-treatment positional cardinality mismatch')
    return matrix,well_rows


def analyze(cache,pair_sha):
    pair_path=ROOT/'results/ram_nuclear_paired_recovery.json'
    if pair_sha!=PAIRS or sha256(pair_path.read_bytes()).hexdigest()!=pair_sha:
        raise ValueError('Different previous nuclear endpoint analysis')
    prior=json.loads(pair_path.read_bytes())['paired_positive_EGF']['pairs']
    matrix,well_rows=frames(cache)
    by_well=[]
    for (day,well,label),idx in sorted(well_rows.items()):
        dose,_,treatment=parse_treatment(label)
        tracing=matrix[idx]
        for hours in ([int(treatment)] if treatment else [1,2,4]):
            for shift in (-1,0,1):
                keep,stats=pooled_window_summary(tracing,hours,shift)
                if not keep.any():
                    raise ValueError('No group with evaluable reporter windows')
                measures={}
                n_exc={}
                for k,v in stats.items():
                    if k.startswith('excursion'):
                        eligible=keep&np.isfinite(v)
                        n_exc[k]=int(eligible.sum())
                        measures[k]=float(v[eligible].mean()) if eligible.any() else None
                    else:
                        measures[k]=float(np.median(v[keep]))
                by_well.append(dict(day=day,well=well,dose=dose,treatment=treatment,hours=hours,shift=shift,
                                    n_total=len(idx),n_complete=int(keep.sum()),excursion_denominators=n_exc,stat=measures))
    groups=defaultdict(list)
    for w in by_well:
        groups[w['day'],w['dose'],w['treatment'],w['hours'],w['shift']].append(w)
    conditions=[]
    for (day,dose,tx,h,offset),wells in sorted(groups.items()):
        if not tx or (day,dose,0.,h,offset) not in groups:
            continue
        controls=groups[day,dose,0.,h,offset]
        deltas={}
        for k in wells[0]['stat']:
            a=[w['stat'][k] for w in wells if w['stat'][k] is not None]
            b=[w['stat'][k] for w in controls if w['stat'][k] is not None]
            deltas[k]=median(a)-median(b) if a and b else None
        conditions.append(dict(day=day,dose=dose,hours=h,shift=offset,treated_wells=len(wells),
                               reference_wells=len(controls),treated_minus_reference=deltas))
    matched=[]
    for r in prior:
        pairs=[c for c in conditions if c['day']==r['day'] and c['dose']==r['ng_ml'] and c['hours']==4]
        if len(pairs)!=3:
            raise ValueError('Incomplete fixation-and-reporter link')
        matched.extend(dict(**r,shift=c['shift'],EKAR=c['treated_minus_reference']) for c in pairs)
    summary={}
    for offset in (-1,0,1):
        pairs=[r for r in matched if r['shift']==offset]
        summary[str(offset)]={}
        for k in ('early_pre','middle','late','late_mid','excursion_0','excursion_2','excursion_3'):
            vals=[r for r in pairs if r['EKAR'][k] is not None]
            if vals:
                summary[str(offset)][k]=dict(n=len(vals),median=median(r['EKAR'][k] for r in vals),
                       positive=sum(r['EKAR'][k]>0 for r in vals),MYC_recovers=sum(r['cMyc']>0 for r in vals),
                       MYC_recovers_with_positive_EKAR=sum(r['cMyc']>0 and r['EKAR'][k]>0 for r in vals))
    return dict(protocol_sha256=sha256(PLAN.read_bytes()).hexdigest(),source_sha256=ERK_SHA,
                paired_fixation_sha256=pair_sha,well_statistics=by_well,conditions=conditions,matched=matched,summary=summary)


if __name__=='__main__':
    from score_flat90_transfer import save
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('cache',type=Path);cli.add_argument('--plan-sha',required=True)
    cli.add_argument('--paired-sha',required=True);args=cli.parse_args()
    if sha256(PLAN.read_bytes()).hexdigest()!=args.plan_sha:
        raise ValueError('Unexpected prospective trace protocol')
    save(ROOT/'results/ram_timed_pd_ekar.json.gz',analyze(args.cache,args.paired_sha))
