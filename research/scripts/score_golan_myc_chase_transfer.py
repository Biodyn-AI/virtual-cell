"""Evaluate a fixed ERK-to-MYC half-life relation in paired stimulation and synthesis-block experiments."""
import argparse
from collections import defaultdict
from math import exp, isfinite, log, log2
from pathlib import Path
from statistics import mean, median
import sys

from scipy.integrate import quad

from audit_myc_signal_dependent_clearance import compare, effective_production, integrate_clearance, intervals
from golan_lavi_rppa_replicates import RAW_SHA, TIMES, WHEEL_SHA
from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha

DURATIONS = (0, 60, 120, 180, 300, 420)
START_HOURS = (.5, 1, 2, 2.5)


def kinase_survival(clocks, signal, half_life, elasticity):
    """The integral of k(t) over a chase gives its labeled-pool survival probability."""
    spans = intervals(clocks)
    require(len(clocks)==len(signal) and all(isfinite(q) and q>0 for q in signal),'Missing positive kinase observation')
    require(isfinite(half_life) and half_life>0 and isfinite(elasticity) and elasticity>=0,'Invalid half-life model')
    hazard, surviving = 0., [1.]
    for d,left,right in zip(spans,signal,signal[1:]):
        integral = quad(lambda f:(left+(right-left)*f)**(-elasticity),0.,1.,epsabs=1e-12,epsrel=1e-12)[0]
        hazard += log(2)*d*integral/half_life
        surviving.append(exp(-hazard))
    return surviving


def chase(sheet):
    header = sheet.row_values(1)
    require(header[:5]==['sample_name','hours_EGF_stimulation','hours_CHX_treatment','hours_MG-132_treatment',
                        'biological_repeat'] and header[6:8]==['MYC','MYC'] and header[11]=='pMAPK1','Changed chase table')
    records = {}
    for i in range(2,sheet.nrows):
        row = sheet.row_values(i)
        key = tuple(row[1:5])
        require(key not in records,'Duplicate sample clock, treatment and biological repeat')
        values = [row[j] for j in [6,7,11]]
        require(all(isinstance(x,(int,float)) and isfinite(x) and x>0 for x in values),'Nonpositive assay intensity')
        records[key]=values

    detailed, errors = [], defaultdict(list)
    rescue = []
    for repeat in (1,2,3):
        for start in START_HOURS:
            base = records[start,0,0,repeat]
            rows = [base]+[records[start+d/60,d/60,0,repeat] for d in DURATIONS[1:]]
            erk = [r[2]/records[0,0,0,repeat][2] for r in rows]
            curves = {f'half{h}-elasticity{b:g}':kinase_survival(DURATIONS,erk,h,b)
                      for h in (10,20) for b in (0,.5,1,2)}
            for index,label in enumerate(('MYC_column_G','MYC_column_H')):
                measured = [row[index]/base[index] for row in rows]
                for name,predicted in curves.items():
                    for clock,p,o in zip(DURATIONS[1:],predicted[1:],measured[1:]):
                        errors[clock,name].append((repeat,label,start,abs(p-o)))
                detailed.append(dict(repeat=repeat,antibody=label,start_h=start,measured_fold=measured,
                                     measured_erk_over_prestimulus=erk,predictions=curves))
                if start==1:
                    for clock,chx_fold in zip(DURATIONS[1:],measured[1:]):
                        combined=records[start+clock/60,clock/60,clock/60,repeat][index]/base[index]
                        rescue.append(dict(repeat=repeat,antibody=label,chase_min=clock,
                                           CHX=chx_fold,CHX_MG132=combined,ratio=combined/chx_fold))
    summary={}
    for (clock,name),values in errors.items():
        summary.setdefault(clock,{})[name]=dict(mae_fold=mean(v[3] for v in values),n=len(values),
                by_antibody={a:mean(v[3] for v in values if v[1]==a) for a in sorted({r[1] for r in values})},
                by_repeat={r:mean(v[3] for v in values if v[0]==r) for r in (1,2,3)})
    return dict(chase_minutes=DURATIONS,rows=detailed,summary=summary,proteasome_inhibitor=rescue)


def stimulation(sheet):
    selected=read_json(RESULTS/'ieg_pulse_golan_forecast.json')
    require(selected['protein_minutes']==list(TIMES),'Different selected MYC forecast clocks')
    native=selected['models']['myc_only']['MYC']['protein_fold']
    source=effective_production(TIMES,native,10)
    official=read_json(RESULTS/'golan_lavi_fos_myc_replicates.json')['genes']['MYC']['replicate_log2_fold']
    header=sheet.row_values(1)
    require(header.count('MYC')==header.count('pMAPK1 (pERK)')==1,'Unresolved stimulation channels')
    plates=defaultdict(list)
    for i in range(2,sheet.nrows):
        row=sheet.row_values(i)
        for label in ['MYC','pMAPK1 (pERK)']:
            value=row[header.index(label)]
            require(isinstance(value,(int,float)) and isfinite(value) and value>0,'Missing paired stimulation measurement')
            plates[int(row[2]),int(row[1]),label].append(value)
    summaries={}
    for repeat in (1,2,3,4):
        measured={}
        for label in ['MYC','pMAPK1 (pERK)']:
            baseline=median(plates[repeat,0,label])
            measured[label]=[median(plates[repeat,t,label])/baseline for t in TIMES]
        myc=measured['MYC']
        require(all(abs(log2(x)-y)<1e-9 for x,y in zip(myc,official[str(repeat)])),'MYC replicate reconstruction changed')
        arms=dict(constant=[1.]*len(TIMES),selected_native=native,
                  conditional_constant_source=integrate_clearance(TIMES,measured['pMAPK1 (pERK)'],[1.]*(len(TIMES)-1),20,1),
                  conditional_native_source=integrate_clearance(TIMES,measured['pMAPK1 (pERK)'],source,20,1))
        summaries[repeat]=dict(measured=measured,scores={k:compare(v,myc) for k,v in arms.items()})
    return dict(minutes=TIMES,replicates=summaries)


def score(workbook,wheel):
    require(sha(workbook)==RAW_SHA and sha(wheel)==WHEEL_SHA,'Workbook or XL reader changed')
    sys.path.insert(0,str(wheel))
    import xlrd
    book=xlrd.open_workbook(file_contents=workbook.read_bytes(),on_demand=True)
    return dict(workbook_sha256=RAW_SHA, reader_sha256=WHEEL_SHA,
                plan_sha256=sha(ROOT/'docs/MYC_KINASE_AND_CHASE_PROTOCOL.md'),script_sha256=sha(Path(__file__)),
                stimulation_forecast_sha256=sha(RESULTS/'ieg_pulse_golan_forecast.json'),
                stimulation=stimulation(book.sheet_by_name('new Figures1,2,4,S3')),
                synthesis_block=chase(book.sheet_by_name('RPPA_figures6,7,S5')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workbook',type=Path)
    cli.add_argument('xlrd_wheel',type=Path)
    args=cli.parse_args()
    save(RESULTS/'golan_myc_kinase_chase_transfer.json.gz',score(args.workbook,args.xlrd_wheel))
