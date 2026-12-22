"""Compare two frozen promoter changes against the biological-replicate RNA inventory."""
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha


def evaluate():
    bounded=RESULTS/'rheb_rsk3_replicate_bounds.json.gz'
    sources=read_json(bounded)['genes']
    summaries={}
    for target in ('RHEB','RPS6KA2'):
        label=target.lower()+'_delayed_response_'
        paths={k:RESULTS/(label+k+'.json.gz') for k in ('tight','standard','fit')}
        forecasts={k:read_json(p) for k,p in paths.items()}
        require(all(forecasts[k]['fit_sha256']==sha(paths['fit']) for k in ('tight','standard')),'Different donor calibration')
        tight=forecasts['tight']['studies'];standard=forecasts['standard']['studies']
        difference=max(abs(p-q) for arm,studies in tight.items() for s,row in studies.items() for effect,curve in row['log2'].items()
                       for p,q in zip(curve,standard[arm][s]['log2'][effect]))
        require(difference<1e-5,'Model tolerances disagree')
        observed=sources[target]['observations']
        enroll={}
        if target=='RHEB':
            for arm in ('EGF','MEK','PI3K'):
                hours=[15,20,30] if arm=='EGF' else [20,30]
                enroll['Benary_'+arm]=[('Benary',arm,[15,20,30].index(h),f'Benary_{arm}_{h}h') for h in hours]
        else:
            enroll['Koeberlin']=[('Koeberlin','RNA',i,f'Koeberlin_{h}h') for i,h in enumerate((9,12,15),1)]
            enroll['medium36']=[('medium36','RNA',1,'medium36_12h')]
            enroll['Gross24']=[('Gross_HGF','RNA',1,'Gross_HGF_24h')]
            enroll['Gross48']=[('Gross_HGF','RNA',2,'Gross_HGF_48h')]
            enroll['Chodosh']=[('Chodosh',str(d),1,f'Chodosh_{d}') for d in (1,3,7.5,15,30)]
        enroll['medium60']=[('medium60','RNA',i,f'medium60_{h}h') for i,h in enumerate((3,6,9,12,15,24),1)]
        studies={}
        for series,conditions in enroll.items():
            results={}
            for s,arm,i,key in conditions:
                row=observed[key];interval=row['all_observed_pairs_strict_improvement_log2']
                pred={a:r[s]['log2'][arm][i] for a,r in tight.items()}
                pred['constant']=0.
                results[key]=dict(forecast=pred,**row,mae={a:abs(p-row['effect']) for a,p in pred.items()},
                    better_in_every_measured_label={a:bool(interval and interval[0]<p<interval[1]) for a,p in pred.items()})
            primary=[r for r in results.values() if r['original_eligible']]
            studies[series]=dict(observations=results,n=len(primary),
                mae={a:mean(r['mae'][a] for r in primary) if primary else None for a in ('constant','native','revised')})
        summaries[target]=dict(studies=studies,forecast_sha256={k:sha(p) for k,p in paths.items()},max_tolerance_difference=difference)
    return dict(targets=summaries,assay_bounds_sha256=sha(bounded))


if __name__=='__main__':
    save(RESULTS/'rheb_rsk3_response_transfer.json.gz',evaluate())
