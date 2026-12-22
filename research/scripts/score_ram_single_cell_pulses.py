"""Test within-well MYC and pERK association with previously registered four-hour PD reporter excursions."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from statistics import mean,median
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from scipy.stats import rankdata
from forecast_ram_nuclear_myc import ROOT,parse_treatment
from score_ram_nuclear_myc import TAG,HEADERS,WORKBOOK
from score_ram_timed_pd_ekar import frames,pooled_window_summary

PLAN=ROOT/'docs/RAM_SINGLE_CELL_PULSE_LINK_PLAN.md'
LIVE_SHA='2100ff7c00a54c6d0d7633909a2122d4ff77804fdf165dc864c45fc725539908'
FIX_SHA='d313da569f0f9dfd569c77d4076f064c1942e0b42ed252c4856917e72583c3cd'


def rank_bins(values):
    return np.floor(3*(rankdata(values,method='average')-.5)/len(values)).astype(int)


def well_association(pulse,intensity,strata,repeats,rng):
    comparisons=0
    total_u=0.
    processed_difference=0.
    random_u=np.zeros(repeats)
    used=0
    shared_strata=0
    for category in np.unique(strata):
        members=strata==category
        positives=pulse[members]
        counts=int(positives.sum())
        n=int(members.sum())
        n_pairs=counts*(n-counts)
        if not n_pairs:
            continue
        measured=intensity[members]
        ranks=rankdata(measured,method='average')
        offset=counts*(counts+1)/2
        total_u+=ranks[positives].sum()-offset
        comparisons+=n_pairs; used+=n; shared_strata+=1
        processed_difference+=n_pairs*(np.median(np.log2(measured[positives]))-np.median(np.log2(measured[~positives])))
        if repeats:
            # Draw uniform label allocations by assigning independent random keys to each cell.
            random_order=np.argpartition(rng.random((repeats,n)),counts-1,axis=1)[:,:counts]
            random_u+=ranks[random_order].sum(axis=1)-offset
    if not comparisons:
        return None,None
    return dict(probability=float(total_u/comparisons),log2_difference=float(processed_difference/comparisons),
                pairs=comparisons,overlap_cells=used,overlap_strata=shared_strata),random_u/comparisons


def intensity_cells(antibody,n_rows):
    if sha256(antibody.read_bytes()).hexdigest()!=WORKBOOK:
        raise ValueError('Unexpected antibody workbook')
    values=np.empty((n_rows,2))
    with zipfile.ZipFile(antibody) as z:
        shared=ET.fromstring(z.read('xl/sharedStrings.xml')).findall(TAG+'si')
        with z.open('xl/worksheets/sheet1.xml') as stream:
            n=0
            for _,row in ET.iterparse(stream,events=['end']):
                if row.tag!=TAG+'row':
                    continue
                n+=1
                if row.get('r')!=str(n):
                    raise ValueError('Noncontiguous nuclear assay row')
                if n==1:
                    labels=[''.join(shared[int(c.findtext(TAG+'v'))].itertext()) for c in row]
                    if labels!=HEADERS:
                        raise ValueError('Different nuclear assay channels')
                else:
                    for slot,column,ix in [(0,'D',3),(1,'B',1)]:
                        c=row[ix]
                        if c.get('r')!=column+str(n) or c.get('t','n')!='n' or c.find(TAG+'f') is not None:
                            raise ValueError('Ambiguous nuclear antibody coordinate')
                        values[n-2,slot]=float(c.findtext(TAG+'v'))
                row.clear()
        if n!=n_rows+1 or not np.isfinite(values).all() or np.min(values)<=0:
            raise ValueError('Nonfinite, nonpositive or unpaired nuclear observations')
    return values


def analyze(source,cache):
    from review_lincs_level3 import read_archive
    fixation,_=read_archive(ROOT/'results/ram_nuclear_myc_transfer.json.gz',FIX_SHA)
    live,_=read_archive(ROOT/'results/ram_timed_pd_ekar.json.gz',LIVE_SHA)
    fixed_wells={(r['day'],r['well']):r for r in fixation['registered_wells']}
    live_wells={(r['day'],r['well'],r['shift']):r for r in live['well_statistics'] if r['hours']==4}
    trace,group=frames(cache)
    protein=intensity_cells(source/'df_ETGs_MCF10A.xlsx',len(trace))
    rows=[]
    permutations=defaultdict(list)
    for (day,well,label),idx in sorted(group.items()):
        dose,_,drug_hours=parse_treatment(label)
        if drug_hours not in (0.,4.):
            continue
        prior=fixed_wells[day,well]
        assay=protein[idx,:]
        if (prior['cells']!=len(idx) or any(np.median(assay[:,i])!=prior['medians'][g] for i,g in enumerate(['cMyc','ppERKnuc']))):
            raise ValueError('Cell reconstruction differs from original fixed-well medians/counts')
        for shift in (-1,0,1):
            complete,signals=pooled_window_summary(trace[idx],4,shift)
            previous=live_wells[day,well,shift]
            if int(complete.sum())!=previous['n_complete']:
                raise ValueError('Previously checked live row eligibility differs')
            for factor in (0,2,3):
                flags=signals[f'excursion_{factor}']
                eligible=np.isfinite(flags)
                k=int(eligible.sum())
                pulse=flags[eligible].astype(bool)
                if k!=previous['excursion_denominators'][f'excursion_{factor}'] or (k and pulse.mean()!=previous['stat'][f'excursion_{factor}']):
                    raise ValueError('Previously scored event prevalence changed')
                if not k:
                    continue
                pre=signals['pre'][eligible];early_drop=-signals['early_pre'][eligible]
                crossed=3*rank_bins(pre)+rank_bins(early_drop)
                for mode, strata in [('stratified',crossed),('unstratified',np.zeros(k,dtype=int))]:
                    reps=2000 if shift==0 and factor==2 and mode=='stratified' else 0
                    for i,g in enumerate(['cMyc','ppERKnuc']):
                        # Both antibody channels receive the same random label allocation for each well.
                        rng=np.random.default_rng(7591+1000*day+well)
                        association,random=well_association(pulse,assay[eligible,i],strata,reps,rng)
                        rows.append(dict(day=day,well=well,dose=dose,PD_h=drug_hours,shift=shift,factor=factor,
                                         mode=mode,pool=g,n_eligible=k,events=int(pulse.sum()),association=association))
                        if association is not None and reps:
                            permutations[(drug_hours,g)].append(random)
    summaries={}
    paired={}
    for shift in (-1,0,1):
        for factor in (0,2,3):
            for mode in ('stratified','unstratified'):
                for gene in ('cMyc','ppERKnuc'):
                    chosen=[r for r in rows if r['shift']==shift and r['factor']==factor and r['pool']==gene and r['mode']==mode]
                    groups=defaultdict(list)
                    for v in chosen:
                        if v['association']:
                            groups[v['day'],v['dose'],v['PD_h']].append(v['association']['probability'])
                    differences={f'{d}|{z}':median(v)-median(groups[d,z,0.]) for (d,z,h),v in groups.items() if h and (d,z,0.) in groups}
                    paired[f'{shift}|{factor}|{mode}|{gene}']=dict(differences=differences,
                         mean_difference=mean(differences.values()) if differences else None)
                    for h in (0.,4.):
                        all_rows=[r for r in chosen if r['PD_h']==h]
                        valid=[r for r in all_rows if r['association']]
                        if not valid:
                            continue
                        probability=mean(r['association']['probability'] for r in valid)
                        report=dict(probability=probability,eligible_wells=len(valid),total_wells=len(all_rows),
                                    mean_log2_difference=mean(r['association']['log2_difference'] for r in valid),
                                    by_day={d:mean(r['association']['probability'] for r in valid if r['day']==d)
                                            for d in sorted({r['day'] for r in valid})})
                        if shift==0 and factor==2 and mode=='stratified':
                            null=np.mean(permutations[h,gene],axis=0)
                            report['null_interval']=np.quantile(null,[.025,.975]).tolist()
                            report['p_two_sided']=float((1+(np.abs(null-.5)>=abs(probability-.5)).sum())/(len(null)+1))
                        summaries[f'{h}|{gene}|{shift}|{factor}|{mode}']=report
    return dict(projected_by_well=rows,summaries=summaries,matched_PD_minus_control=paired,source_SHA256=[FIX_SHA,LIVE_SHA],
                no_biological_cell_identifiers=True,protocol_sha256=sha256(PLAN.read_bytes()).hexdigest())


if __name__=='__main__':
    from score_flat90_transfer import save
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path);cli.add_argument('cache',type=Path)
    cli.add_argument('--plan-sha',required=True);args=cli.parse_args()
    if sha256(PLAN.read_bytes()).hexdigest()!=args.plan_sha:
        raise ValueError('Different numeric linkage registration')
    save(ROOT/'results/ram_single_cell_pulse_link.json.gz',analyze(args.source,args.cache))
