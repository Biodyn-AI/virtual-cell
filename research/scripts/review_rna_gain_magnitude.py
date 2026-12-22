"""Quantify the sizes and cross-study consistency of formerly flat RNA improvements."""
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha


def summarize_magnitude(gains,threshold):
    up={g:sorted(s for s,d in studies.items() if d>threshold) for g,studies in gains.items()}
    down={g:sorted(s for s,d in studies.items() if d< -threshold) for g,studies in gains.items()}
    return dict(at_least={str(n):sorted(g for g,v in up.items() if len(v)>=n) for n in range(1,6)},
                increases_in_accuracy=up,decreases_in_accuracy=down,
                gains_in_two_with_no_loss_of_that_size=sorted(g for g in gains if len(up[g])>=2 and not down[g]))


def review():
    old=RESULTS/'flat_rna_study_balanced_reliability.json.gz';fifth=RESULTS/'chodosh_hgf_rna_score.json.gz'
    published=RESULTS/'flat_rna_chodosh_five_study_reliability.json.gz'
    earlier=read_json(old)['genes'];table=read_json(fifth)['primary']['panels']['all']
    gains={g:{s:r['constant']-r['model'] for s,r in studies.items()} for g,studies in earlier.items()}
    for g,err in table['fitted']['by_gene_mae'].items():
        gains[g]['Chodosh_HGF']=table['constant']['by_gene_mae'][g]-err
    by_cut={str(t):summarize_magnitude(gains,t) for t in (1e-6,.01,.05,.10)}
    require(by_cut[str(1e-6)]['at_least']==read_json(published)['variants']['fitted']['replicated'],'The original 89-gene roster changed')
    averages={g:mean(v.values()) for g,v in gains.items() if v}
    return dict(study_gains_log2=gains,equal_study_mean_gain_by_gene=averages,thresholds=by_cut,
                measured_in_at_least={str(n):sorted(g for g,v in gains.items() if len(v)>=n) for n in range(1,6)},
                source_sha256={p.name:sha(p) for p in (old,fifth,published,Path(__file__))})


if __name__=='__main__':
    save(RESULTS/'flat_rna_five_study_gain_magnitude.json.gz',review())
