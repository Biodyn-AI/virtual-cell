"""Check both integration tolerances and bind the two MEK perturbations to their forecasts."""
from pathlib import Path

from score_flat90_transfer import RESULTS,read_json,require,save,sha

OUTPUT=RESULTS/'myc_erk_synthesis_external_seal.json.gz'


def seal():
    variants={}
    for strength in ('full','half'):
        paths=[RESULTS/('myc_erk_synthesis_'+strength+tag+'.json.gz') for tag in ('','_tight')]
        a,b=map(read_json,paths)
        require(a['sbml_sha256']==b['sbml_sha256'] and a['weight']==b['weight'],'Different MYC model or calibration')
        differences=[]
        for study,v in a['cohorts'].items():
            for condition,curves in v['log2_vs_control'].items():
                for g,curve in curves.items():
                    differences.extend(abs(x-y) for x,y in zip(curve,b['cohorts'][study]['log2_vs_control'][condition][g],strict=True))
        require(max(differences)<1e-5,'Unconverged MYC forecast')
        variants[strength]=dict(files={p.name:sha(p) for p in paths},max_log2_difference=max(differences),
                                weight=b['weight'],pivot_nM=b['pivot_nM'],sbml_sha256=b['sbml_sha256'],lincs=b['cohorts']['lincs'])
    ktr=RESULTS/'lincs_pd0325901_ktr_conditional.json.gz'
    require(sha(ktr)=='7af81994d2b7f317390d39b1d9962cc0b22ffac03846b6abada846327ef98223','Wrong independent reporter calibration')
    return dict(variants=variants,primary='full',primary_residual=.1,compounds=['PD0325901','selumetinib'],
                donor_sha256=sha(RESULTS/'benary_single_cell_external_score.json.gz'),reporter_sha256=sha(ktr),
                kinase_forecast_sha256=sha(RESULTS/'lincs_mek_kinase_forecast_tight.json.gz'),sealer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    save(OUTPUT,seal())
