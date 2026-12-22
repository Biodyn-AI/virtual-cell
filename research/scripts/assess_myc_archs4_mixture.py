"""Compare Gross and McLean using identical transcript identities and matched estimates in both studies."""
from itertools import product
from pathlib import Path
from statistics import mean

from review_myc_transcript_mixture import PROTEIN,gross_sources,ratios,shared_weights
from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def supported(tpms,counts,samples,cutoff):
    members=set.intersection(*(set(tpms[w]) & set(counts[w]) for w in samples))
    return sorted(g for g in members if min(tpms[w][g] for w in samples)>=1. and min(counts[w][g] for w in samples)>=cutoff)


def study(folds):
    files=[RESULTS/f'myc_archs4_{name}.json.gz' for name in ('tpm','transcript')]
    inputs=[read_json(f) for f in files]
    require(all(not source['missing'] for source in inputs) and inputs[0]['samples'].keys()==inputs[1]['samples'].keys()
            and inputs[0]['transcript_row'].keys()==inputs[1]['transcript_row'].keys(),'Incomplete or incompatible receiving releases')
    for gsm,row in inputs[0]['samples'].items():
        second=inputs[1]['samples'][gsm]
        require(row['series']==second['series'] and row['title']==second['title'],'Source release changed biological identity')
    tpms,counts=[{gsm:r['values'] for gsm,r in x['samples'].items()} for x in inputs]
    _,gross=gross_sources()
    mclean={arm:[s['GSM'] for s in SAMPLES if s['group']==arm] for arm in ('PBS','EGF')}
    scores={}
    for label,gross_arms in gross.items():
        for threshold in (20,0):
            studies={}
            for name,arms in [('Gross',gross_arms),('McLean',mclean)]:
                all_samples=arms['PBS']+arms['EGF']
                allowed=supported(tpms,counts,all_samples,threshold)
                def condition_means(pbs,egf):
                    return {g:{a:mean(tpms[w][g] for w in wells) for a,wells in [('PBS',pbs),('EGF',egf)]} for g in allowed}
                cols=condition_means(arms['PBS'],arms['EGF'])
                dropped={f'{p} / {e}':ratios(condition_means([v for v in arms['PBS'] if v!=p],[v for v in arms['EGF'] if v!=e]),folds[name])
                         for p,e in product(arms['PBS'],arms['EGF'])}
                totals={g:mean(sum(tpms[w].values()) for w in wells) for g,wells in arms.items()}
                studies[name]=dict(arms=arms,protein_fold=folds[name],per_transcript=cols,point=ratios(cols,folds[name]),
                                   omissions=dropped,all_ten_transcript_TPM_fold=totals['EGF']/totals['PBS'])
            joint=shared_weights([v['per_transcript'] for v in studies.values()],[folds[n] for n in studies])
            scores[f'{label}_minimum_counts_{threshold}']=dict(studies=studies,joint=joint)
    return dict(windows=scores,protein_inputs=folds,captured_bytes={x['level']:sum(x['ranges']['block_bytes'] for _ in x['ranges']['sha256']) for x in inputs},
                source_sha256={p.name:sha(p) for p in files},unit='matched transcript TPM in same ARCHS4 resource',reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'myc_archs4_mixture_feasibility.json.gz',study(PROTEIN))
