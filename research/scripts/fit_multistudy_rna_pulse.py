"""Estimate an EGF RNA production pulse using five studies and inherited gene-specific clearance."""
import argparse
from hashlib import sha256
from math import isfinite, log2
from pathlib import Path
from statistics import mean

from native_rna_coverage import RESULTS, read, write
from score_gupta_rna_stock import SCORE, guide_contrasts, validate_forecast
from score_pol2_rna_transfer import metrics

SOURCES = {'Zeisel':'gse24391_score','Kiselev':'gse69822_score','Lauriola':'gse53405_score',
           'Wolfer':'gse14987_protocol_score','Bossel':'gse33538_protocol_score'}
HALF = RESULTS/'flat90_turnover_bound_diagnostic.json.gz'
ROSTER = RESULTS/'flat90_gupta_stock_freeze.json'
PLAN = RESULTS.parent/'docs/RNA_MULTI_STUDY_PULSE_PROTOCOL.md'
FREEZE = RESULTS/'multistudy_rna_pulse_freeze.json.gz'
PARENT = RESULTS/'flat90_nuclear_proxy_parent.json.gz'
MODES = {'pulse_60min':60.,'sustained_180min':180.}
GRID = [i/4 for i in range(-16,17)]


def stock(minute, half, log2_synthesis, pulse):
    if (not all(isfinite(x) for x in (minute,half,log2_synthesis,pulse)) or
        minute<0 or half<=0 or pulse<=0):
        raise ValueError('Expected finite rates and positive half-life and pulse duration')
    # Solve dM/dt = k*(u-M) from M=1. When u returns to one, the displaced stock relaxes.
    rise=1.-2.**(-min(minute,pulse)/half)
    recovery=2.**(-max(0.,minute-pulse)/half)
    return 1.+(2.**log2_synthesis-1.)*rise*recovery


def fit_amplitude(studies, half, pulse):
    if not studies:
        return dict(log2_synthesis=0.,grid_fit=0.,supported_studies=0,available_studies=0)
    # Each study gets exactly one vote in the objective, irrespective of its sampling frequency.
    errors={study:[mean(abs(log2(stock(t,half,a,pulse))-y) for t,y in points) for a in GRID]
            for study,points in studies.items()}
    def best(loss):
        return min(range(len(GRID)),key=lambda i:(loss[i],abs(GRID[i])))
    chosen=GRID[best([mean(values) for values in zip(*errors.values())])]
    supporters=sum(GRID[best(loss)]*chosen>0 for loss in errors.values())
    survive=len(studies)>=3 and supporters/len(studies)>=.6
    return dict(log2_synthesis=chosen/2 if survive else 0.,grid_fit=chosen,
                supported_studies=supporters,available_studies=len(studies))


def observations(roster):
    history={g:{} for g in roster}
    for name,suffix in SOURCES.items():
        study=read(RESULTS/f'flat90_{suffix}.json.gz')
        if 'central' in study:
            allowed=set(study['central']['summaries']['resolved']['genes'])
            curves={g:c for g,c in study['observed_log2'].items() if g in allowed}
        else:
            curves={g:r.get('observed_log2') for g,r in study['genes'].items()}
        for g in roster:
            curve=curves.get(g)
            if curve is None:
                continue
            if len(curve)!=len(study['minutes']):
                raise ValueError('Historical timestamps and observations disagree')
            points=[(t,y) for t,y in zip(study['minutes'],curve) if 0<t<=180 and y is not None]
            if not all(isfinite(y) for _,y in points):
                raise ValueError('Nonfinite historical response')
            if points:
                history[g][name]=points
    return history


def freeze():
    spec=read(ROSTER)
    names=sorted(spec['target_ids'])
    histories=observations(names)
    halves=read(HALF)['half_life_minutes']
    fits={}
    forecasts={}
    validation={}
    for mode,pulse in MODES.items():
        fits[mode]={g:fit_amplitude(histories[g],halves[g],pulse) for g in names}
        forecasts[mode]={g:[log2(stock(t,halves[g],fits[mode][g]['log2_synthesis'],pulse))
                            for t in spec['minutes']] for g in names}
        validation[mode]={}
        for held in SOURCES:
            errors={}
            for g,studies in histories.items():
                if held not in studies:
                    continue
                fit=fit_amplitude({k:v for k,v in studies.items() if k!=held},halves[g],pulse)
                values=studies[held]
                yhat=[log2(stock(t,halves[g],fit['log2_synthesis'],pulse)) for t,_ in values]
                errors[g]=dict(held_fit=fit['log2_synthesis'],prediction=yhat,observed=values,
                               mae=mean(abs(h-y) for h,(_,y) in zip(yhat,values)),
                               constant=mean(abs(y) for _,y in values))
            panels={}
            for label,group in [('all',names),('persistent',spec['repeat_misses'])]:
                usable=[errors[g] for g in group if g in errors]
                panels[label]={k:mean(r[k] for r in usable) for k in ('constant','mae')}
                panels[label].update(n=len(usable),won=sum(r['mae']<r['constant'] for r in usable))
            validation[mode][held]=dict(panels=panels,individual_errors=errors)
    sources=[ROSTER,HALF,PARENT,PLAN,Path(__file__),*(RESULTS/f'flat90_{s}.json.gz' for s in SOURCES.values())]
    return dict(minutes=spec['minutes'],fits=fits,forecasts=forecasts,leave_one_study_out=validation,
                half_minutes={g:halves[g] for g in names},sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sources})


def checked_fit():
    fitted=read(FREEZE)
    for p in (ROSTER,HALF,PARENT,PLAN,Path(__file__)):
        if sha256(p.read_bytes()).hexdigest()!=fitted['sha256'][p.name]:
            raise ValueError('Stored calibration and model sources disagree')
    return fitted


def score():
    model=checked_fit()
    primary=read(SCORE)
    spec=read(ROSTER)
    roster=spec['target_ids']
    arms={**model['forecasts'],'parent':validate_forecast(read(PARENT),roster),'constant':{g:[0.]*4 for g in roster}}
    elig={g:r for g,r in primary['genes'].items() if r['eligible']}
    panels={'all':list(elig),'persistent':spec['repeat_misses']}
    outcomes={}
    for method,field in [('primary','tpm'),('estimated_counts','estimated_counts'),('unscaled_TPM','tpm')]:
        factors=primary['summary'][method]['size_factors']
        curves={g:guide_contrasts(r[field],factors) for g,r in elig.items()}
        outcomes[method]={label:metrics(arms,{g:v[label] for g,v in curves.items()},panels) for label in
                          ('guide_balanced','NT1','NT2','NT1_rep1','NT1_rep2')}
    genes={g:{arm:mean(abs(h-y) for h,y in zip(pred[g][1:],r['observed']['guide_balanced'][1:]))
              for arm,pred in arms.items()} for g,r in elig.items()}
    return dict(summary=outcomes,individual_primary_mae=genes,forecast_sha256=sha256(FREEZE.read_bytes()).hexdigest(),
                study_score_sha256=sha256(SCORE.read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    for action in ('freeze','score'):
        sub.add_parser(action)
    forecast=sub.add_parser('predict',help='Predict log₂ RNA stock after EGF using the frozen calibration')
    forecast.add_argument('gene')
    forecast.add_argument('minutes',type=float,nargs='+')
    forecast.add_argument('--mode',choices=MODES,default='pulse_60min')
    args=cli.parse_args()
    if args.action=='freeze':
        write(FREEZE,freeze())
    elif args.action=='score':
        write(RESULTS/'multistudy_rna_pulse_carrera.json.gz',score())
    else:
        m=checked_fit()
        if args.gene not in m['half_minutes'] or any(t<0 or t>180 for t in args.minutes):
            cli.error('Use a covered gene and times between zero and 180 minutes')
        for t in args.minutes:
            value=stock(t,m['half_minutes'][args.gene],m['fits'][args.mode][args.gene]['log2_synthesis'],MODES[args.mode])
            print(f'{args.gene}\t{t:g}\t{log2(value):.8f}')
