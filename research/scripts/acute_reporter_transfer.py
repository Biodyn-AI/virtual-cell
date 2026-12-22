"""Predict live ERK/AKT reporter responses to a lower EGF and insulin dose."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


TIMES=(15,30,60,90,120,180,240,360)
REPLICATES=('fig2','figs3')
MARKERS={'ERK':'pErk','Akt':'pAkt'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signal_at_dose(at_one, at_hundred, dose, method):
    """Interpolate kinase excess from measured 1 and 100 ng/mL responses."""
    if dose <= 0 or not all(math.isfinite(v) for v in (at_one,at_hundred,dose)):
        raise ValueError('Expected finite measurements and a positive ligand dose')
    low, high=max(at_one,0),max(at_hundred,0)
    if method=='log_linear':
        fraction=min(1.,max(0.,math.log10(dose)/2))
        return (1-fraction)*low+fraction*high
    if method!='hill':raise ValueError('Unrecognized dose law')
    if high<=low:return (high+low)/2
    if high>=100*low:
        # Limiting case when the observed range is at least linear in dose.
        return high*dose/100
    half=100*(high-low)/(100*low-high)
    return low*(1+half)*dose/(half+dose)


def scale_response(high_log2, ratio):
    if not 0<=ratio<=1 or not math.isfinite(high_log2):raise ValueError('Invalid dose response')
    return math.log2(1+(2**high_log2-1)*ratio)


def native_ratio(vehicle,high,low):
    if high<=vehicle:return None
    return max(0.,min(1.,(low-vehicle)/(high-vehicle)))


def measured(dirpath,level,rep,marker,baseline_frames):
    paths=[dirpath/'reporters'/level/rep/group/(marker+'Ratio.csv') for group in ('divided','undivided')]
    # Both future-fate groups are combined before scoring the acute cell population.
    tracks=np.vstack([np.genfromtxt(p,delimiter=',',usecols=range(baseline_frames+max(TIMES)//15)) for p in paths])
    base=np.median(tracks[:,:baseline_frames],axis=1)
    courses={}
    for minute in TIMES:
        signal=tracks[:,baseline_frames-1+minute//15]
        keep=np.isfinite(signal)&(signal>0)&np.isfinite(base)&(base>0)
        courses[minute]={'value':float(np.median(np.log2(signal[keep]/base[keep]))),'tracked':int(keep.sum())}
    return courses


def freeze(sources):
    from acute_signal_transfer import read_inputs
    _,_,_,observed=read_inputs(sources)
    grades=[json.loads((sources/f'combined_{tol}.json').read_text()) for tol in ('1e-8','1e-10')]
    if grades[0]['model_sha256']!=grades[1]['model_sha256']:raise ValueError('Changed native model')
    max_gap=0.
    rows=[]
    for frames in (5,4):
        for rep in REPLICATES:
            for marker,pmark in MARKERS.items():
                high=measured(sources,'high_dose',rep,marker,frames)
                for t in TIMES:
                    ratios={'no_change':0.,'high_dose':1.,'one_tenth':.1,'one_half':.5,
                            'fixed_saturation':.7 if marker=='ERK' else 1.}
                    native_keys=['pERK'] if marker=='ERK' else ['known_S473_AKT','AKT_inclusive']
                    for k in native_keys:
                        values=[]
                        for g in grades:
                            ix=g['times'].index(t)
                            values.append(native_ratio(*(g['conditions'][cond][k][ix] for cond in ('vehicle','high','low'))))
                        if all(v is not None for v in values):max_gap=max(max_gap,abs(values[0]-values[1]))
                        elif values[0]!=values[1]: raise ValueError('Native dose-response eligibility differs')
                        ratios['native' if k!='AKT_inclusive' else 'native_inclusive']=values[1]
                    for assay,(signals,_) in observed.items():
                        donor=signals['MCF 10A']
                        for curve in ('log_linear','hill'):
                            total={}
                            for level, doses in (('low',(2,1000)),('high',(20,10000))):
                                total[level]=sum(signal_at_dose(*[
                                    float(np.interp(t,[10,30,90],[2**donor[ligand,d,clock,pmark]-1 for clock in (10,30,90)]))
                                    for d in (1,100)], dose, curve) for ligand,dose in zip(('EGF','INS'),doses))
                            ratios[assay+'_'+curve]=native_ratio(0,total['high'],total['low'])
                    predictions={m:scale_response(high[t]['value'],r) if r is not None else None for m,r in ratios.items()}
                    rows.append(dict(baseline_frames=frames,acquisition=rep,marker=marker,time=t,high=high[t],
                                     low_high_excess_ratios=ratios,predictions=predictions))
    if max_gap>1e-4:raise ValueError('Inconsistent mechanistic dose ratios')
    return dict(rows=rows,native_grade_max_ratio_difference=max_gap,
                model_sha256=grades[0]['model_sha256'],
                donor_sha256={p.name if 'reporters' not in p.parts else str(p.relative_to(sources)):sha(p) for p in
                              [*sorted((sources/'reporters/high_dose').rglob('*Ratio.csv')),sources/'hms20138.xls',sources/'hms20140.xls',
                               *(sources/f'combined_{tol}.json' for tol in ('1e-8','1e-10'))]})


def evaluate(sources,path):
    frozen=json.loads(path.read_text())
    recorded=[]
    for frames in (5,4):
        for rep in REPLICATES:
            for marker in MARKERS:
                obs=measured(sources,'low_dose',rep,marker,frames)
                for row in frozen['rows']:
                    if (row['baseline_frames'],row['acquisition'],row['marker'])==(frames,rep,marker):
                        recorded.append({**row,'low':obs[row['time']]})
    summary={}
    for frames in (5,4):
        grouped={}
        for selection in ('all_specific','ERK','Akt','Akt_early'):
            keep=[r for r in recorded if r['baseline_frames']==frames and (
                (selection=='all_specific' and (r['marker']=='ERK' or r['time']>60)) or
                (r['marker']==selection and (selection=='ERK' or r['time']>60)) or
                (selection=='Akt_early' and r['marker']=='Akt' and r['time']<=60))]
            methods=set.intersection(*(set(r['predictions']) for r in keep))
            performance={}
            by_acquisition={}
            for method in sorted(methods):
                if any(r['predictions'][method] is None for r in keep):continue
                by_acquisition[method]={rep:mean(mean(abs(r['predictions'][method]-r['low']['value'])
                                                      for r in keep if r['acquisition']==rep and r['marker']==marker)
                                                  for marker in sorted({r['marker'] for r in keep})) for rep in REPLICATES}
                performance[method]=mean(by_acquisition[method].values())
            grouped[selection]={'n':len(keep),'MAE':performance,'by_acquisition':by_acquisition}
        summary[frames]=grouped
    return dict(forecast_sha256=sha(path),rows=recorded,summary=summary,
                target_sha256={str(p.relative_to(sources)):sha(p) for p in sorted((sources/'reporters/low_dose').rglob('*Ratio.csv'))})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','score'))
    cli.add_argument('source_dir',type=Path)
    cli.add_argument('frozen',nargs='?',type=Path,help='Frozen predictions required for scoring')
    args=cli.parse_args()
    if args.command=='score' and args.frozen is None:cli.error('Scoring requires the frozen forecast')
    report=freeze(args.source_dir) if args.command=='freeze' else evaluate(args.source_dir,args.frozen)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
