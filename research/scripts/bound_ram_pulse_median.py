"""Bound the four-hour cross-sectional MYC median attributable to the size of the detected pulse subset."""
import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import median
import numpy as np
from forecast_ram_nuclear_myc import ROOT,parse_treatment
from review_lincs_level3 import read_archive
from score_ram_single_cell_pulses import FIX_SHA,LIVE_SHA,intensity_cells
from score_ram_timed_pd_ekar import frames,pooled_window_summary


def median_bound(values,pulses):
    if values.ndim!=1 or values.shape!=pulses.shape or pulses.dtype!=bool or not np.isfinite(values).all():
        raise ValueError('Expected one finite antibody measurement and pulse flag per cell')
    k=int(pulses.sum());n=len(values)
    if k>=n:
        raise ValueError('No evaluable cells after removal')
    ordered=np.sort(values)
    return dict(n=n,removed=k,all=float(np.median(ordered)),after_observed=float(np.median(values[~pulses])),
                after_highest=float(np.median(ordered[:n-k])),after_lowest=float(np.median(ordered[k:])))


def analyze(source,cache):
    fixed,_=read_archive(ROOT/'results/ram_nuclear_myc_transfer.json.gz',FIX_SHA)
    live,_=read_archive(ROOT/'results/ram_timed_pd_ekar.json.gz',LIVE_SHA)
    accepted={(r['day'],r['well']):r for r in fixed['registered_wells']}
    registered={(r['day'],r['well'],r['shift']):r for r in live['well_statistics'] if r['treatment']==4}
    matrix,roster=frames(cache)
    expression=intensity_cells(source/'df_ETGs_MCF10A.xlsx',len(matrix))[:,0]
    references=defaultdict(list);results=defaultdict(list)
    ledger=[]
    for (day,well,label),idx in sorted(roster.items()):
        dose,_,duration=parse_treatment(label)
        if duration not in (2.,4.):
            continue
        values=expression[idx]
        if np.median(values)!=accepted[day,well]['medians']['cMyc']:
            raise ValueError('Earlier well-median reconstruction failed')
        if duration==2.:
            references[day,dose].append(float(np.median(values)))
            continue
        for shift in (-1,0,1):
            _,columns=pooled_window_summary(matrix[idx],4,shift)
            previous=registered[day,well,shift]
            for factor in (0,2,3):
                field=f'excursion_{factor}'
                flags=columns[field]
                pulse=flags==1.
                known=int(np.isfinite(flags).sum())
                if known!=previous['excursion_denominators'][field] or (known and int(pulse.sum())/known!=previous['stat'][field]):
                    raise ValueError('Previously scored pulse membership mismatch')
                # An unclassified cell stays in the population unless it has an actually detected pulse.
                bound=median_bound(values,pulse)
                if not bound['after_highest']<=bound['after_observed']<=bound['after_lowest']:
                    raise ValueError('Order-statistic bound violation')
                results[day,dose,shift,factor].append(bound)
                ledger.append(dict(day=day,dose=dose,well=well,shift=shift,factor=factor,n_classifiable=known,**bound))
    contrasts=[]
    for (day,dose,shift,factor),four in sorted(results.items()):
        if (day,dose) not in references:
            continue
        two=median(references[day,dose])
        contrasts.append(dict(day=day,dose=dose,shift=shift,factor=factor,n_four=len(four),n_two=len(references[day,dose]),
                              fold={k:log2(median(row[k] for row in four)/two) for k in ('all','after_observed','after_highest','after_lowest')}))
    summary={}
    for shift in (-1,0,1):
        for factor in (0,2,3):
            chosen=[v for v in contrasts if v['shift']==shift and v['factor']==factor]
            for subset in (0,1,2,3):
                sample=[r for r in chosen if not subset or r['day']==subset]
                metrics={k:dict(median=median(r['fold'][k] for r in sample),increases=sum(r['fold'][k]>0 for r in sample))
                         for k in sample[0]['fold']}
                summary[f'{shift}|{factor}|{subset}']=dict(conditions=len(sample),metrics=metrics,
                           median_maximum_attributable=median(r['fold']['all']-r['fold']['after_highest'] for r in sample))
    return dict(posthoc=True,source_sha256=[FIX_SHA,LIVE_SHA],well_ledger=ledger,contrasts=contrasts,summary=summary)


if __name__=='__main__':
    from score_flat90_transfer import save
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path);cli.add_argument('cache',type=Path)
    args=cli.parse_args()
    save(ROOT/'results/ram_pulse_median_bound.json.gz',analyze(args.source,args.cache))
