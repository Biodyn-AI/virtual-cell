"""Count gene-specific wins in four independent MCF10A studies, preserving shared study membership."""
from math import log2
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha


def summarize(symbols,outcomes):
    genes={}
    for g in symbols:
        comparisons={name:dict(study=study,model_mae=records[g][0],constant_mae=records[g][1],
                               improvement=records[g][1]-records[g][0],win=records[g][1]-records[g][0]>1e-6)
                     for name,(study,records) in outcomes.items() if g in records}
        memberships={a['study'] for a in comparisons.values()}
        studies={study:[r['win'] for r in comparisons.values() if r['study']==study] for study in memberships}
        genes[g]=dict(comparisons=comparisons,independent_studies_observed=len(studies),
                      independent_studies_with_a_win=sum(any(v) for v in studies.values()),
                      consistent_within_study={k:all(v) for k,v in studies.items()})
    return dict(genes=genes,observed=sum(bool(v['comparisons']) for v in genes.values()),
                replicated={str(n):sorted(g for g,v in genes.items() if v['independent_studies_with_a_win']>=n) for n in range(1,5)},
                consistently_improved_in_two_or_more_studies=sorted(g for g,v in genes.items() if sum(v['consistent_within_study'].values())>=2),
                never_improved=sorted(g for g,v in genes.items() if v['comparisons'] and v['independent_studies_with_a_win']==0),
                untested=sorted(g for g,v in genes.items() if not v['comparisons']))


def study():
    paths={}
    def read(name):
        p=RESULTS/name;paths[name]=sha(p);return read_json(p)
    reg=read('flat90_gupta_stock_freeze.json')
    carrera=read('carrera_independent_score_review.json.gz');outcomes={}
    outcomes['EGF_30_to_180_min']=('Carrera',{g:[r['models'][k]['mae'] for k in ('pol2','constant')]
                                              for g,r in carrera['genes'].items() if r['eligible']})
    bulk=read('ccne2_medium_release_external_score.json.gz')['observed']['median_ratio']
    model=read('ccne2_medium_release_native_tight.json.gz')
    stocks=model['concentration_nM']['60']['1.0']
    scores={}
    for g,r in bulk.items():
        observed=r['release']
        if all(m['eligible'] for m in observed.values()):
            a=[(log2(stocks[g][model['hours'].index(int(h))]/stocks[g][0]),m['pooled']) for h,m in observed.items()]
            scores[g]=[mean(abs(pred-obs) for pred,obs in a),mean(abs(obs) for _,obs in a)]
    outcomes['growth_medium_release']=('full_medium',scores)
    benary=read('benary_single_cell_external_score.json.gz')['summaries']
    for arm,key in [('EGF','EGF_1.0'),('MEK','MEK_0.1'),('PI3K','PI3K_0.1')]:
        grouped=benary[arm]['median_ratio']['broad']['mean']
        outcomes['single_cell_'+arm]=('Benary',{g:[v,grouped['constant']['gene_mae'][g]] for g,v in grouped['native_'+key]['gene_mae'].items()})
    broad=read('lincs_gefitinib_level3_score.json.gz')['analyses']['primary']['summaries']['all']['all']['genes']
    outcomes['gefitinib_doses']=('Broad_LJP006',{g:[r['dose_mixture'],r['constant']] for g,r in broad.items()})
    drugs=read('lincs_mek_drug_response.json.gz')['drugs']
    for drug,x in drugs.items():
        rows=x['summaries']['all']['all']['per_gene_mae']
        outcomes[drug+'_doses']=('Broad_LJP006',{g:[r['central'],r['constant']] for g,r in rows.items()})
    palbo=read('palbociclib_prespecified_june3.json.gz')['scores']['windows']['24h_1.11uM']['all']['per_gene_mae']
    outcomes['palbociclib_matched_dose']=('Broad_LJP006',{g:[r['shrunk'],r['constant']] for g,r in palbo.items()})
    symbols=reg['target_ids']
    require(len(symbols)==89 and [len(r) for _,r in outcomes.values()][:2]==[85,81],'Changed primary cohorts')
    report=summarize(symbols,outcomes)
    return dict(**report,repeat_misses=reg['repeat_misses'],identities=symbols,practical_tie_threshold_abs_log2=1e-6,
                source_sha256=paths,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'flat_rna_four_study_coverage.json.gz',study())
