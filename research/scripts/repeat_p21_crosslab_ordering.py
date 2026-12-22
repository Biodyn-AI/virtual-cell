"""Audit whether the same 90 frozen p21 methods maintain their ordering in three laboratories."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
from scipy.stats import spearmanr


def donor_selection(scores,recipient):
    donors=[row for site,row in scores.items() if site!=recipient]
    if not donors:raise ValueError('Missing source laboratory')
    names=sorted(donors[0])
    if any(set(row)!=set(names) for row in donors):raise ValueError('Different donor rosters')
    return max(names,key=lambda n:sum(row[n] for row in donors)/len(donors))


def summarize(results):
    paths=[results/'repeat_p21_lang88_held.json',results/'repeat_p21_cambridge93_held.json']
    earlier,cambridge=[json.loads(p.read_text()) for p in paths]
    sites={**{k:r['methods'] for k,r in earlier['groups'].items()},'cambridge':cambridge['results']['full']['both']['methods']}
    scores={site:{k:m['spearman'] for k,m in methods.items()} for site,methods in sites.items()}
    names=sorted(scores['harvard'])
    if len(names)!=90 or any(set(row)!=set(names) for row in scores.values()):raise ValueError('Incompatible frozen methods')
    intact='phase_blend_rpe_intact';assays={};overlap={}
    for site,bank in scores.items():
        rank=sorted(names,key=lambda k:-bank[k]);donor=donor_selection(scores,site)
        rx={'best':rank[0],'best_rho':bank[rank[0]],'nominee_rho':bank[intact],'nominee_rank':sites[site][intact]['rank'],
            'donor_selected':donor,'donor_selected_rho':bank[donor],'donor_selected_rank':sites[site][donor]['rank'],
            'per_method':{m:{'rho':bank[m],'rank':sites[site][m]['rank']} for m in names}}
        for term in ('clearance_disabled','p53_disabled'):
            ref='phase_blend_rpe_'+term
            # The Lang expanded F88 file retains the original transfer nominee in its paired table;
            # use the previously issued phase-specific review for intervals on the phase nominee.
            r=sites[site] if site=='cambridge' else json.loads((results/'repeat_p21_phase88_held.json').read_text())['groups'][site]['methods']
            rx[term]={'gain':bank[intact]-bank[ref],'interval_95':r[ref]['nominee_minus_method_95']}
        assays[site]=rx
    for a,b in itertools.combinations(scores,2):
        x=[scores[a][n] for n in names];y=[scores[b][n] for n in names]
        overlap[a+'_'+b]={'method_order_spearman':float(spearmanr(x,y).statistic),
                          'top10_intersection':sorted({k for k in names if sites[a][k]['rank']<=10}&{k for k in names if sites[b][k]['rank']<=10})}
    paths.append(results/'repeat_p21_phase88_held.json')
    return dict(candidates=90,sites=assays,between_sites=overlap,exploratory=True,
        donors='Equal mean held Spearman from other two laboratories; alphabetical tie break',
        checksums={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__=='__main__':
    root=Path(sys.argv[1]);out=summarize(root)
    (root/'repeat_p21_three_lab_ordering.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
