"""Score single-drug RNA responses and the paired differential trajectory for two receptor inhibitors."""
import argparse
import csv
import gzip
from math import isfinite
from pathlib import Path
from statistics import mean,median

from forecast_her2_kinase_inhibition import FORECAST,PLAN
from score_egfr_kinase_block import HOURS,after_marker,summarize
from score_flat90_transfer import REG,RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import ROSTER,TIMES,sample_probe_curve

SAMPLES=[f'GSM{i}' for i in range(569991,570007)]


def paired_probe_contrast(egfr,her2,genes,cutoff,clocks):
    rows={g:[] for g in genes}
    for probe in egfr.keys()&her2.keys():
        e,h=egfr[probe],her2[probe]
        require(e['gene']==h['gene'],'Probe gene disagrees between drug studies')
        require(all(len(r[k])==clocks for r in (e,h) for k in ('detection_p','deposited_log2')),'Inconsistent clocks')
        if max(e['detection_p']+h['detection_p'])<cutoff:
            x,y=e['deposited_log2'],h['deposited_log2']
            rows[e['gene']].append([(a-x[0])-(b-y[0]) for a,b in zip(x,y)])
    return {g:[median(v) for v in zip(*series)] if series else [None]*clocks for g,series in rows.items()}


def study_probes(folder,roster):
    genes=read_json(REG)['genes']
    detected={}
    with gzip.open(folder/'raw.txt.gz','rt') as f:
        raw=csv.DictReader(f,delimiter='\t')
        require(all(s+'.Detection Pval' in raw.fieldnames for s in SAMPLES),'Unrecognized raw detection columns')
        for r in raw:
            p=r['ID_REF']
            if p not in roster or r['SYMBOL'] not in genes[roster[p]['gene']]['accepted_symbols']:
                continue
            require(p not in detected,'Duplicate probe in raw data')
            values=[float(r[s+'.Detection Pval']) if r[s+'.Detection Pval'] not in ('','NA','null') else 1. for s in SAMPLES]
            require(all(isfinite(x) and 0<=x<=1 for x in values),'Invalid detection probability')
            detected[p]=values
    scored={}
    with gzip.open(folder/'series_matrix.txt.gz','rt') as f:
        after_marker(f,'!series_matrix_table_begin')
        reader=csv.DictReader(f,delimiter='\t')
        require(reader.fieldnames==['ID_REF',*SAMPLES],'HER2 array accession or clock ordering changed')
        for r in reader:
            p=r['ID_REF']
            if p not in detected:
                continue
            require(p not in scored,'Duplicate processed probe')
            curve=[]
            for i,s in enumerate(SAMPLES):
                if r[s] in ('','NA','null'):
                    detected[p][i]=1.
                    curve.append(0.)
                else:
                    curve.append(float(r[s]))
            require(all(isfinite(x) for x in curve),'Nonfinite processed measurement')
            scored[p]=dict(gene=roster[p]['gene'],deposited_log2=curve,detection_p=detected[p])
    return scored


def score(folder,forecast_sha):
    require(sha(FORECAST)==forecast_sha,'Numerical forecast differs from its pre-acquisition digest')
    prediction=read_json(FORECAST)
    require(prediction['plan_sha256']==sha(PLAN) and prediction['minutes']==TIMES,'Forecast protocol changed')
    metadata=(folder/'samples.soft').read_text()
    require(all(f'!Sample_title = CP724,714-treated_MCF10A_{h}hour' in metadata for h in HOURS) and
            '#VALUE = Log2-transformed, quantile-normalized signal' in (folder/'sample.soft').read_text(),
            'Incompatible assay schedule or normalized expression scale')
    egfr_source=RESULTS/'egfr_kinase_block_gse23135_score.json.gz'
    egfr=read_json(egfr_source)['source_probe_records']
    her2=study_probes(folder,egfr)
    registry=read_json(ROSTER)
    genes=list(registry['target_ids'])
    groups={'all':genes,'persistent':registry['repeat_misses']}
    slots=[TIMES.index(h*60) for h in HOURS]
    grid=RESULTS/'egfr_receptor_activity_grid.json.gz'
    upstream=read_json(grid)['models']
    select=lambda series:{g:[series[g][i] for i in slots] for g in genes}
    null={g:[0.]*len(HOURS) for g in genes}
    single={r:select(arm['rna_log2']) for r,arm in prediction['arms'].items()}
    differential={}
    for e in ['0','0.1','0.3','0.5']:
        e_forecast=select(upstream[e]['rna_log2'])
        for h in ['0','0.1','0.3','0.5']:
            differential[f'EGFR_{e}_HER2_{h}']={g:[x-y for x,y in zip(e_forecast[g],single[h][g])] for g in genes}
    summaries={}
    by_gene={g:[(r['deposited_log2'],r['detection_p']) for r in her2.values() if r['gene']==g] for g in genes}
    for cutoff in (.01,.05):
        observed={g:sample_probe_curve(rows,cutoff,True) for g,rows in by_gene.items()}
        paired=paired_probe_contrast(egfr,her2,genes,cutoff,len(HOURS))
        for mode,curves,arms in [('HER2',observed,single),('EGFR_minus_HER2',paired,differential)]:
            forecasts={**arms,'constant':null}
            summaries[f'{mode}_p{cutoff}']=dict(observed=curves,scores={label:{
                window:summarize(forecasts,curves,roster,indices) for window,indices in
                [('all',range(1,len(HOURS))),('3h',[1]),('24h',[8])]} for label,roster in groups.items()},
                gene_mae={g:{k:mean(abs(x-y) for x,y in zip(v[g][1:],c[1:])) for k,v in forecasts.items()}
                          for g,c in curves.items() if None not in c})
    common=sorted(her2.keys()&egfr.keys())
    baseline=[her2[p]['deposited_log2'][0]-egfr[p]['deposited_log2'][0] for p in common]
    return dict(source_sha256={p.name:sha(p) for p in [folder/'raw.txt.gz',folder/'series_matrix.txt.gz',
                folder/'samples.soft',folder/'sample.soft',egfr_source,grid]},forecast_sha256=forecast_sha,
                plan_sha256=sha(PLAN),scorer_sha256=sha(Path(__file__)),hours=HOURS,studies=['GSE23135','GSE23138'],
                raw_probe_comparison=dict(common=len(common),identical_baseline_count=sum(x==0 for x in baseline),
                                          median_abs_baseline_difference=median(map(abs,baseline))),
                HER2_probe_records=her2,analyses=summaries)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--forecast-sha256',required=True)
    args=parser.parse_args()
    save(RESULTS/'her2_kinase_inhibition_rna_score.json.gz',score(args.source,args.forecast_sha256))
