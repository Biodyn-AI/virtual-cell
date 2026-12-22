"""Validate delayed MYC compensation on a repeat PD0325901 batch and previously unexamined trametinib wells."""
import argparse
from pathlib import Path
from statistics import median

from extract_ljp005_wells import SEAL
from review_lincs_level3 import summarize_panel
from score_flat90_transfer import RESULTS,read_json,require,save,sha

DIGEST='2450b6ff37df5d72380585ec93f0a76c9a321db037d0a2bd0cc328467d7e3a95'


def observed_clocks(plates,genes,symbols):
    collected={g:{} for g in symbols};physical={};counts={}
    for name,p in plates.items():
        physical[name]={g:{} for g in symbols}
        for dose,w in p['drug'].items():
            clock=(p['hours'],float(dose));counts[clock]=counts.get(clock,0)+1
            for g,ident in symbols.items():
                r=genes[ident];v=r[w]-median(r[c] for c in p['DMSO'])
                collected[g].setdefault(clock,[]).append(v);physical[name][g][clock]=v
    return {g:{k:median(v) for k,v in cells.items()} for g,cells in collected.items()},counts,physical


def score(path):
    require(sha(SEAL)==DIGEST,'LJP005 seal changed')
    seal=read_json(SEAL);signals=read_json(path)
    require(signals['forecast_seal_sha256']==DIGEST,'Target wells opened under a different model')
    future=RESULTS/'myc_adaptive_ljp005_tight.json.gz'
    require(sha(future)==seal['tight_sha256'],'Adaptive trajectory changed')
    adaptive=read_json(future);fixed=read_json(RESULTS/'myc_erk_synthesis_external_seal.json.gz')['variants']
    parent=read_json(RESULTS/'lincs_mek_kinase_forecast_tight.json.gz')
    for n,d in seal['sources'].items():
        require(sha(RESULTS/n)==d,'Changed signed comparator')
    all_scores={}
    for drug,plates in adaptive['plates'].items():
        obs,counts,physical=observed_clocks(plates,signals['genes'],adaptive['gene_to_entrez'])
        require(counts[3,1.11]==counts[24,1.11]==3 and len(counts)==12,'Incomplete primary or dose grid')
        curves={};myc_curves={}
        for h,d in counts:
            i=adaptive['minutes'].index(h*60)
            base=parent['by_activity']['0.1']['rna_log2_vs_vehicle'];dynamic=adaptive['by_residual']['0.1']['rna_log2_vs_vehicle']
            general={g:{'native':v[i],'adaptive':dynamic[g][i],'constant':0.} for g,v in base.items()}
            myc={'MYC':dict(general['MYC'],**{s:r['lincs']['log2_vs_control']['0.1']['m_MYC'][i] for s,r in fixed.items()},
                            empirical_prior=adaptive['fit']['empirical_log2'][[3,24].index(h)])}
            curves.setdefault(str(h),{})[str(d)]={'log2_vs_untreated':general}
            myc_curves.setdefault(str(h),{})[str(d)]={'log2_vs_untreated':myc}
        def review(values,clocks):
            return dict(MYC=summarize_panel(values,myc_curves,['MYC'],clocks),
                        broad=summarize_panel(values,curves,adaptive['native_genes'],clocks),
                        persistent=summarize_panel(values,curves,adaptive['persistent'],clocks))
        windows={'primary_1.11uM':[(3,1.11),(24,1.11)],'all':sorted(counts),'3h':sorted(k for k in counts if k[0]==3),
                 '24h':sorted(k for k in counts if k[0]==24)}
        windows.update({f'{h}h_{d:g}uM':[(h,d)] for h,d in counts})
        projections={n:review(obs,c) for n,c in windows.items()}
        individuals={p:review(values,sorted(values['MYC'])) for p,values in physical.items()}
        observed={g:{f'{h}:{d}':v for (h,d),v in s.items()} for g,s in obs.items()}
        recovery={d:obs['MYC'][24,d]-obs['MYC'][3,d] for h,d in counts if h==3}
        all_scores[drug]=dict(primary_and_sensitivities=projections,replicate_plates=individuals,
                              observed_log2=observed,MYC_late_minus_early=recovery,replicate_counts={f'{h}:{d}':v for (h,d),v in counts.items()})
    return dict(drugs=all_scores,raw_source_sha256=signals['source_sha256'],compact_sha256=sha(path),
                forecast_seal_sha256=DIGEST,level=signals['level'],scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source',type=Path);args=cli.parse_args()
    scored=score(args.source);save(RESULTS/('ljp005_myc_rna_'+scored['level']+'.json.gz'),scored)
