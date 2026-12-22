"""Post hoc comparison of HGF to EGF directly, excluding the shared PBS controls."""
from math import log2
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_hgf_broad_rna_transfer import gene_contrast


def direct_contrast(hgf,egf,hgf_prediction,egf_prediction):
    measured=gene_contrast(egf,hgf)
    if not measured['eligible']:
        return None
    forecast=hgf_prediction-egf_prediction
    observed=measured['log2']
    return dict(observed_log2=observed,predicted_log2=forecast,model_error=abs(forecast-observed),
                equal_ligands_error=abs(observed),pairwise_observed=measured['pairwise_log2'])


def review():
    sources=[RESULTS/n for n in ('hgf_broad_rna_external_score.json.gz','flat90_gse152409_score.json.gz',
                                 'hgf_broad_rna_tight.json.gz','flat90_gupta_stock_freeze.json')]
    hgf,egf,future,roster=map(read_json,sources)
    predictions=future['models']['pol2']['log2_vs_pbs']
    output={}
    for label,old in [('clean','primary'),('all_nominal','all_nominal')]:
        output[label]={}
        for study in egf['source']['groups'][old]:
            h=study['hour'];i=future['minutes'].index(h*60)
            enrolled=hgf['windows'][label][str(h)]
            require(set(study['PBS'])==set(enrolled['PBS']) and not (set(study['EGF'])&set(enrolled['HGF'])),'Different assay clock or reused treatment')
            rows={}
            for g in roster['target_ids']:
                a=[hgf['samples'][str(s)][g] for s in enrolled['HGF']]
                b=[egf['genes'][g]['sample_tpm'][str(s)] for s in study['EGF']]
                r=direct_contrast(a,b,predictions['HGF'][g][i],predictions['E'][g][i])
                if r is not None:
                    rows[g]=r
            panels={}
            for key,panel in [('all',roster['target_ids']),('persistent',roster['repeat_misses'])]:
                chosen=[rows[g] for g in panel if g in rows]
                panels[key]=dict(n=len(chosen),model_mae=mean(s['model_error'] for s in chosen),
                                 baseline_mae=mean(s['equal_ligands_error'] for s in chosen),
                                 wins=sum(s['equal_ligands_error']-s['model_error']>1e-6 for s in chosen))
            output[label][h]=dict(HGF=enrolled['HGF'],EGF=study['EGF'],rows=rows,panels=panels)
    return dict(windows=output,source_sha256={p.name:sha(p) for p in sources},reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(RESULTS/'hgf_egf_direct_ligand_review.json.gz',review())
