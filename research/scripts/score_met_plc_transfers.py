"""Evaluate the Gross-only PLC catalytic fit on previously inspected experiments."""
from math import log2
from pathlib import Path
from statistics import mean

from forecast_accornero_akt import occupancy_bounds
from fit_met_plc_catalysis import OUTPUT
from score_chodosh_hgf_rna import REGISTRATION,score_arrays
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_hgf_availability_transfer import compare


def gross_rna(study,forecast,registered):
    groups={**registered['panels'],'RPS6KA2':['RPS6KA2'],'PRKCB':['PRKCB'],'RASGRP3':['RASGRP3']}
    result={}
    for label,clocks in study['windows'].items():
        result[label]={}
        for clock,comparisons in clocks.items():
            i=forecast['minutes'].index(60*int(clock));result[label][clock]={}
            for reference,original in comparisons.items():
                genes={}
                for g,r in original['genes'].items():
                    h=forecast['HGF_ng_ml']['40']['rna_log2_vs_vehicle'][g][i]
                    e=forecast['EGF_ng_ml']['10']['rna_log2_vs_vehicle'][g][i] if reference=='vs_EGF' else 0.
                    genes[g]={**r,'met_plc':h-e,'met_plc_abs_error':abs(h-e-r['observed_log2'])}
                panels={}
                for p,ids in groups.items():
                    obs={g:genes[g]['observed_log2'] for g in ids if g in genes}
                    if not obs:
                        continue
                    panels[p]={m:compare(obs,{g:genes[g][m] for g in obs}) for m in ('nominal','fitted','met_plc')}
                    if p in original['panels']:
                        require(original['panels'][p]['nominal']==panels[p]['nominal'] and
                                original['panels'][p]['fitted']==panels[p]['fitted'],'Gross reference replay failed')
                result[label][clock][reference]=dict(records=genes,panels=panels)
    return result


def proteins(future,erk,akt):
    times=future['minutes'][1:];h=future['HGF_ng_ml']['20']['species_groups_nmol'];e=future['EGF_ng_ml']['20']['species_groups_nmol']
    direct={t:log2((h['pERK'][i]/h['total_ERK'][i])/(e['pERK'][i]/e['total_ERK'][i])) for i,t in enumerate(future['minutes']) if t}
    def akt_pools(v):
        return {'certain':v['known_S473_AKT'],'ambiguous':v['undetermined_mono_AKT'],'total':v['total_AKT']}
    bounds=occupancy_bounds(akt_pools(h),akt_pools(e))
    errors={}
    for name,obs,p in [('ERK',erk['primary_log2_HGF_vs_EGF'],direct),
                       ('AKT_certain',akt['measured_log2_HGF_EGF'],dict(zip(times,bounds['certain_only'][1:]))),
                       ('AKT_inclusive',akt['measured_log2_HGF_EGF'],dict(zip(times,bounds['include_free_mono'][1:])))]:
        errors[name]=dict(observed=obs,met_plc_forecast=p,met_plc_mae=mean(abs(obs[str(t)]-p[t]) for t in times))
    return errors


def score():
    old=RESULTS/'hgf_availability_gross_transfer.json.gz';chado=RESULTS/'chodosh_hgf_rna_score.json.gz'
    phospho=RESULTS/'accornero_hgf_erk_figure1b.json';akt=RESULTS/'accornero_akt_s473_transfer.json'
    a,b=[RESULTS/f'met_plc_transfer_{h}h_tight.json.gz' for h in (18,24)]
    overnight,day=read_json(a),read_json(b)
    require(overnight['fit_sha256']==day['fit_sha256']==sha(OUTPUT),'Different candidate between cohorts')
    reg=read_json(REGISTRATION);known=read_json(chado);ref=read_json(old)
    i=overnight['minutes'].index(240)
    doses={d:{'nominal':v['nominal'],'fitted':{g:y[i] for g,y in overnight['HGF_ng_ml'][d]['rna_log2_vs_vehicle'].items()}}
           for d,v in known['forecast_log2'].items()}
    updated=score_arrays(reg,known['physical_log2_expression'],doses)
    for p,r in updated['primary']['panels'].items():
        require(r['nominal']==known['primary']['panels'][p]['nominal'],'Chodosh primary reference changed')
    require(updated['primary']['observed']==known['primary']['observed'],'Chodosh measured contrast changed')
    return dict(Gross_RNA=gross_rna(ref,overnight,reg),Chodosh_RNA_candidate=updated,
                Accornero_proteins=proteins(day,read_json(phospho),read_json(akt)),
                source_sha256={p.name:sha(p) for p in (old,chado,phospho,akt,a,b,REGISTRATION,OUTPUT,Path(__file__))})


if __name__=='__main__':
    save(RESULTS/'met_plc_retrospective_transfer.json.gz',score())
