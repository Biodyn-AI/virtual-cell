"""Locate Gross RNA gains that rely on native EGF-bound PLC across the registered cell models."""
from math import isclose,isfinite
from pathlib import Path
from statistics import mean

from forecast_egf_plc_ip3 import FRACTIONS,forecast_path
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def gene_errors(observed,models):
    require(len(observed)==2 and all(len(v)==2 for v in models.values())
            and all(isfinite(x) for a in [observed,*models.values()] for x in a), 'Two complete Gross contrasts required')
    errors={k:[abs(o-p) for o,p in zip(observed,v)] for k,v in models.items()}
    mean_errors={k:mean(v) for k,v in errors.items()}
    return dict(observed_log2=observed,predicted_log2=models,errors=errors,constant_mae=mean(map(abs,observed)),
                native_mae=mean_errors['native'],withdrawn_minus_native_mae=mean_errors['withdrawn']-mean_errors['native'],
                wins_against_constant={k:sum(v<abs(o)-1e-6 for v,o in zip(y,observed)) for k,y in errors.items()})


def review():
    historical=RESULTS/'flat_rna_five_study_gain_magnitude.json.gz'
    gross=RESULTS/'flat90_gse152409_score.json.gz'
    panel=RESULTS/'egf_plc_ip3_calcium_rna_score.json.gz'
    roster=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    programs={k:read_json(forecast_path(k))['cohorts']['18'] for k in FRACTIONS}
    measurements=read_json(gross)
    independent=read_json(historical)['study_gains_log2']
    genes={}
    for gene in roster['target_ids']:
        observed=measurements['genes'][gene]['observed_log2'][1:]
        arms={k:[v['by_EGF_ng_ml']['10']['rna_log2_vs_vehicle'][gene][v['minutes'].index(t)] for t in (1440,2880)]
              for k,v in programs.items()}
        genes[gene]=dict(**gene_errors(observed,arms),external_gain=independent[gene])
    report=read_json(panel)['Gross']['RNA']
    groups={}
    for label,ids in [('all_89',roster['target_ids']),('persistent',roster['repeat_misses'])]:
        for i,h in enumerate(('24','48')):
            for k in programs:
                require(isclose(mean(genes[g]['errors'][k][i] for g in ids),report[h][k][label]['fitted_mae'],abs_tol=1e-12),
                        'Per-gene mean differs from earlier registered molecular panel')
        groups[label]={}
        for cutoff in (1e-6,.01,.05,.10):
            decreased=sorted([g for g in ids if genes[g]['withdrawn_minus_native_mae']>cutoff],
                             key=lambda g:-genes[g]['withdrawn_minus_native_mae'])
            improved=sorted(g for g in ids if genes[g]['withdrawn_minus_native_mae'] < -cutoff)
            replicated=[g for g in decreased if sum(e>cutoff for e in independent[g].values())>=2]
            groups[label][str(cutoff)]=dict(deteriorated_after_withdrawal=decreased,improved_after_withdrawal=improved,
                     deteriorated_and_nonconstant_improvement_in_two_other_studies=replicated)
    return dict(genes=genes,groups=groups,source_sha256={p.name:sha(p) for p in [historical,gross,panel,
                  *(forecast_path(k) for k in programs),Path(__file__)]})


if __name__=='__main__':
    path=RESULTS/'egf_plc_rna_gene_dependence.json.gz'
    save(path,review())
    print(sha(path))
