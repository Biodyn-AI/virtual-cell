"""Replay the fitted CDKN1B promoter through four archived growth-factor challenges."""
from hashlib import sha256
from statistics import mean

from forecast_cdkn1b_akt import GENE_FIT,model_xml
from replay_human_mature_rna_chase import subset_curves
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_rasgrp3_historical import ARRAYS,NUCLEAR,forecast_path


def replay():
    from fit_erk_rna_response import forecast
    from forecast_flat_rna_promoters import PROTOCOLS
    from score_pol2_rna_transfer import paired_forecast
    fit=read_json(GENE_FIT);xml=model_xml(fit['weight'])
    require(sha256(xml.encode()).hexdigest()==fit['candidate_sha256'],'Wrong fitted promoter')
    parent=read_json(forecast_path('native'))['studies']
    genes=sorted(read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids']);scores={};source_ids={}
    groups=[(18,1.56,False,ARRAYS[:2]),(24,3.12,False,ARRAYS[2:]),(48,3.12,True,[NUCLEAR])]
    for hours,dose,paired,studies in groups:
        clocks={s:([0,30] if paired else PROTOCOLS[s][2]) for s in studies};shared=sorted({t for times in clocks.values() for t in times})
        label='+'.join(studies);run=forecast(xml,genes,label,protocol=(hours,dose,shared),paired=paired)
        logfold=paired_forecast(run,label,hours,dose,shared,paired)
        for study,minutes in clocks.items():
            path=RESULTS/('flat90_nuclear_challenge_score.json.gz' if paired else f'flat90_{study.lower()}_score.json.gz')
            prior=read_json(path)
            obs={g:([0.,r['observed_log2']] if paired else r['observed_log2'])
                 for g,r in prior['genes'].items() if g in genes and (r.get('primary',True) if paired else True) and
                 r.get('observed_log2') is not None and (paired or all(x is not None for x in r['observed_log2']))}
            native=parent[study]['log2'];updated=subset_curves(logfold,shared,minutes)
            arms={'constant':{g:[0.]*len(minutes) for g in obs},'native':native,'candidate':updated}
            require('CDKN1B' in obs and all(len(obs[g])==len(minutes) for g in obs),'Changed transcript roster or clock')
            errors={arm:{g:mean(abs(a-b) for a,b in zip(curve[g][1:],y[1:])) for g,y in obs.items()} for arm,curve in arms.items()}
            scores[study]=dict(minutes=minutes,eligible=len(obs),CDKN1B_observed=obs['CDKN1B'],
                               CDKN1B_forecast={arm:r['CDKN1B'] for arm,r in arms.items()},
                               CDKN1B_mae={k:v['CDKN1B'] for k,v in errors.items()},
                               other_genes_mae={k:mean(e for g,e in v.items() if g!='CDKN1B') for k,v in errors.items()},
                               largest_other_gene_forecast_delta=max(abs(a-b) for g in obs if g!='CDKN1B' for a,b in zip(native[g],updated[g])),
                               all_gene_mae=errors,solver_checks=run['all_state_precision'])
            source_ids[study]=sha(path)
    return dict(studies=scores,assay_sha256=source_ids,candidate_sha256=fit['candidate_sha256'],gene_fit_sha256=sha(GENE_FIT),
                native_forecasts_sha256=sha(forecast_path('native')))


if __name__=='__main__':
    save(RESULTS/'cdkn1b_egf_profile_collateral.json.gz',replay())
