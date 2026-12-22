"""Evaluate the one-point HGF signaling calibration against other clocks, readouts and ligands in Gross."""
from math import log2
from pathlib import Path
from statistics import mean

from fit_hgf_signal_availability import FIT,HP,EP
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def compare(observed,forecast):
    require(bool(observed) and observed.keys()==forecast.keys(),'Unmatched targets')
    errors={g:abs(v-forecast[g]) for g,v in observed.items()}
    return dict(n=len(errors),fitted_mae=mean(errors.values()),constant_mae=mean(abs(v) for v in observed.values()),
                wins=sum(errors[g]+1e-6<abs(v) for g,v in observed.items()),
                matching_signs=sum(v*forecast[g]>0 for g,v in observed.items()))


def score():
    roster=RESULTS/'flat90_gupta_stock_freeze.json'
    tight=RESULTS/'hgf_signal_transfer_18h_tight.json.gz'
    original=RESULTS/'hgf_broad_rna_tight.json.gz'
    vehicle_source=RESULTS/'hgf_broad_rna_external_score.json.gz'
    direct_source=RESULTS/'hgf_egf_direct_ligand_review.json.gz'
    future=read_json(tight);nominal=read_json(original);gene_roster=read_json(roster)
    vehicle=read_json(vehicle_source)['windows'];direct=read_json(direct_source)['windows']
    require(future['fit_sha256']==sha(FIT) and future['sbml_sha256']==nominal['models']['pol2']['sbml_sha256'],'Incompatible HGF models')
    hgf=future['HGF_ng_ml']['40'];egf=future['EGF_ng_ml']['10']['rna_log2_vs_vehicle']
    output={};max_anchor=0.
    for label in vehicle:
        output[label]={}
        for h in ('24','48'):
            i=future['minutes'].index(int(h)*60);j=nominal['minutes'].index(int(h)*60)
            measurements=vehicle[label][h]['measurements']
            contrast={'vs_PBS':{g:r['log2'] for g,r in measurements.items() if r['eligible']},
                      'vs_EGF':{g:r['observed_log2'] for g,r in direct[label][h]['rows'].items()}}
            output[label][h]={}
            for arm,observed in contrast.items():
                genes={}
                for g,v in observed.items():
                    e=egf[g][i] if arm=='vs_EGF' else 0.
                    guesses={name:curve['rna_log2_vs_vehicle'][g][i]-e for name,curve in hgf.items()}
                    ref=nominal['models']['pol2']['log2_vs_pbs']
                    anchored=ref['HGF'][g][j]-(ref['E'][g][j] if arm=='vs_EGF' else 0.)
                    max_anchor=max(max_anchor,abs(anchored-guesses['nominal']))
                    genes[g]=dict(observed_log2=v,**guesses)
                panels={}
                for name,ids in [('all',gene_roster['target_ids']),('persistent',gene_roster['repeat_misses']),('RPS6KA2',['RPS6KA2']),('MYC',['MYC']),('DUSP6',['DUSP6'])]:
                    picks=[g for g in ids if g in genes]
                    if picks:
                        panels[name]={model:compare({g:genes[g]['observed_log2'] for g in picks},{g:genes[g][model] for g in picks})
                                      for model in ('nominal','fitted')}
                output[label][h][arm]=dict(genes=genes,panels=panels)
    require(max_anchor<1e-5,'Nominal whole-cell replay changed the previously evaluated forecast')
    fit=read_json(FIT);raw=read_json(HP);e=read_json(EP)
    offset=(fit['egf_nmol']-fit['egf_fold']*fit['vehicle_nmol'])/(fit['egf_fold']-1)
    require(offset>=0,'Common background interpretation requires a nonnegative signal')
    signals={}
    for h,observed_h in zip(raw['rppa_hours'],raw['pERK_log2_HGF_minus_PBS'],strict=True):
        i=future['minutes'].index(60*h)
        observed_e=next(r['observed_log2'] for r in e['timepoints'] if r['hours']==h)
        e_amount=future['EGF_ng_ml']['10']['pERK_nmol'][i];control=future['vehicle_pERK_nmol'][i]
        signals[h]={m:dict(observed_hgf_egf=observed_h-observed_e,predicted_hgf_egf=log2((r['pERK_nmol'][i]+offset)/(e_amount+offset)),
                           observed_hgf_vehicle=observed_h,predicted_hgf_vehicle=log2((r['pERK_nmol'][i]+offset)/(control+offset))) for m,r in hgf.items()}
    return dict(windows=output,Gross_pERK=signals,common_signal_offset_nmol=offset,maximum_nominal_replay_error_log2=max_anchor,
                source_sha256={p.name:sha(p) for p in (tight,original,roster,vehicle_source,direct_source,FIT,HP,EP,Path(__file__))})


if __name__=='__main__':
    save(RESULTS/'hgf_availability_gross_transfer.json.gz',score())
