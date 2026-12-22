"""Check the frozen five-study RNA model on archived cohorts excluded from its calibration."""
import argparse
from math import isfinite,log2
from pathlib import Path
from statistics import mean

from fit_multistudy_rna_pulse import FREEZE,MODES,checked_fit,stock
from score_flat90_amit import aggregate_probes,read_matrix
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def cohort_errors(calibration,mode,clocks,observed,hard):
    individual={}
    for gene,values in observed.items():
        if gene not in calibration['half_minutes'] or values is None:
            continue
        require(len(clocks)==len(values),'Observation time count mismatch')
        usable=[(t,y) for t,y in zip(clocks,values) if t>0 and y is not None]
        if not usable:
            continue
        require(all(isfinite(y) and isfinite(t) for t,y in usable),'Nonfinite RNA fold or time')
        fit=calibration['fits'][mode][gene]['log2_synthesis']
        half=calibration['half_minutes'][gene]
        predicted=[log2(stock(t,half,fit,MODES[mode])) for t,_ in usable]
        individual[gene]=dict(null_mae=mean(abs(y) for _,y in usable),
                              model_mae=mean(abs(h-y) for h,(_,y) in zip(predicted,usable)))
    groups={}
    for label,genes in [('all',individual),('persistent',hard)]:
        rows=[individual[g] for g in genes if g in individual]
        groups[label]=dict(n=len(rows),wins=sum(r['model_mae']<r['null_mae'] for r in rows),
                           **{k:mean(r[k] for r in rows) if rows else None for k in ('model_mae','null_mae')})
    return dict(**groups,genes=individual)


def assessment(amit_matrix):
    fitted=checked_fit()
    studies={'Amit':'flat90_gse6784_score','Nuclear_30min':'flat90_nuclear_challenge_score',
             'Koberlin':'flat90_gse254479_score','Gross':'flat90_gse152409_score','Pradeep':'flat90_gse18938_matrigel_score'}
    registered=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    clocks_and_observations={}
    hashes={}
    for label,filename in studies.items():
        source=RESULTS/(filename+'.json.gz')
        prior=read_json(source)
        hashes[label]=sha(source)
        if label=='Nuclear_30min':
            curves={g:[0.,r['observed_log2']] for g,r in prior['genes'].items() if r['primary']}
            clocks=[0,30]
        elif label=='Pradeep':
            curves=prior['observed_log2']
            clocks=prior['minutes']
        else:
            curves={g:r['observed_log2'] for g,r in prior['genes'].items()}
            clocks=prior['minutes']
        clocks_and_observations[label]=(clocks,curves)
        if label=='Amit':
            require(sha(amit_matrix)==prior['source']['matrix_sha256'],'Amit processed matrix changed')
            strict={g:r['all_present_probes'] for g,r in prior['genes'].items()}
            signals=read_matrix(amit_matrix,{p for probes in strict.values() for p in probes})
            detected={g:aggregate_probes(probes,signals,len(clocks))[0] for g,probes in strict.items()}
            clocks_and_observations['Amit_detected']=(clocks,detected)
    summaries={}
    for label,(clocks,curves) in clocks_and_observations.items():
        for horizon,slots in [('within_3h',[i for i,t in enumerate(clocks) if 0<t<=180]),
                              ('beyond_3h',[i for i,t in enumerate(clocks) if t>180])]:
            if slots:
                observed={g:[v[i] for i in slots] for g,v in curves.items() if v is not None}
                summaries[label+'_'+horizon]={m:cohort_errors(fitted,m,[clocks[i] for i in slots],observed,
                                              registered['repeat_misses']) for m in MODES}
    return dict(summaries=summaries,sources=hashes,forecast_sha256=sha(FREEZE),
                amit_matrix_sha256=sha(amit_matrix),script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('amit_matrix',type=Path)
    save(RESULTS/'multistudy_rna_pulse_external_cohorts.json.gz',assessment(cli.parse_args().amit_matrix))
