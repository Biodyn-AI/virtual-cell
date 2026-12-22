"""Compare two signed native MEK challenges with their directly measured RNA landmarks."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from extract_lincs_level3_wells import ROOT
from review_lincs_level3 import observations, read_archive, summarize_panel

STANDARD = '592804fa1eaee12a26016ed5791d72a49891cc15e7582763dcd030c10d1e1905'
TIGHT = 'bb230a66b88d49b7fd9cdbb6ff1490172108c59e6ff6db389964d7baf85e8041'
GEFITINIB = '338bd0172d013e78ec11fd7161fa119dc9e98fa78cebb2aeef060382cc6092ca'


def panels_and_windows(design, drug):
    if drug not in ('PD0325901','selumetinib'):
        raise ValueError('Unregistered MEK compound')
    clocks = [(h,d) for h in design['hours'] for d in design['doses_uM']]
    windows = {'all': clocks}
    for h in design['hours']:
        windows[f'{h}h'] = [(t,d) for t,d in clocks if t==h]
    for h,d in clocks:
        windows[f'{h}h_{d:g}uM'] = [(h,d)]
    if drug=='PD0325901':
        windows['omit_exposed'] = [c for c in clocks if c!=(24,.37)]
        windows['24h_omit_exposed'] = [c for c in clocks if c[0]==24 and c[1]!=.37]
    return {'all':design['native_genes'],'persistent':design['persistent'],'MYC':['MYC']},windows


def forecast_map(native, drug, ktr, observed_gefitinib):
    out = {}
    for h in native['hours']:
        out[str(h)] = {}
        t = native['minutes'].index(60*h)
        for dose in native['doses_uM']:
            curves = {}
            for gene in native['gene_to_entrez']:
                row = {str(r):native['by_activity'][str(r)]['rna_log2_vs_vehicle'][gene][t] for r in native['residuals']}
                forecasts = {'constant':0.,'central':row['0.1'], 'gefitinib_observation':observed_gefitinib[gene][f'{h}:{dose}']}
                forecasts.update({'residual_'+r:v for r,v in row.items()})
                if drug=='PD0325901':
                    target = str(ktr['mapping'][ktr['primary']][str(dose)]['residual'])
                    forecasts['ktr_conditional'] = row[target]
                    forecasts['ktr_complete_above_anchor'] = row['0.0'] if dose >= .1 else row[target]
                curves[gene] = forecasts
            out[str(h)][str(dose)] = {'log2_vs_untreated':curves}
    return out


def score(directory, ktr_sha):
    out = ROOT/'results'
    native,native_sha = read_archive(out/'lincs_mek_kinase_forecast.json.gz', STANDARD)
    tighter,tight_sha = read_archive(out/'lincs_mek_kinase_forecast_tight.json.gz', TIGHT)
    ktr,conditional_sha = read_archive(out/'lincs_pd0325901_ktr_conditional.json.gz', ktr_sha)
    gefitinib,gefitinib_sha = read_archive(out/'lincs_level3_independent.json.gz', GEFITINIB)
    if ktr['empirical_gefitinib_sha256']!=gefitinib_sha or native['model_sha256']!=ktr['simulation']['model_sha256']:
        raise ValueError('Different native kinase or empirical comparator')
    difference = max(abs(v-w) for r,arm in native['by_activity'].items() for g,x in arm['rna_log2_vs_vehicle'].items()
                     for v,w in zip(x,tighter['by_activity'][r]['rna_log2_vs_vehicle'][g]))
    if difference>=1e-5:
        raise ValueError('Unconverged compound RNA forecasts')
    checks,results = {},{}
    for drug,plates in native['plates'].items():
        measured,digest = read_archive(directory/f'lincs_{drug.lower()}_level3_wells.json.gz')
        meta = measured['sources']
        if meta['forecast_sha256']!=native_sha or meta['treatment']!=drug or (drug=='PD0325901' and meta['conditional_forecast_sha256']!=conditional_sha):
            raise ValueError('RNA and forecast identity mismatch')
        design = dict(native,plates=plates)
        obs, coverage = observations(design,measured['genes'],set())
        predictions = forecast_map(native,drug,ktr,gefitinib['analyses']['june_primary']['log2_vs_plate_vehicle'])
        panels,windows = panels_and_windows(design,drug)
        summaries = {w:{p:summarize_panel(obs,predictions,target,clocks) for p,target in panels.items()}
                     for w,clocks in windows.items()}
        if any(len(x)!=3 or any(n<24 for n in x.values()) for x in coverage.values()):
            raise ValueError('Incomplete three-plate replication or vehicle groups')
        exact = {g:{f'{h}:{d}':v for (h,d),v in values.items()} for g,values in obs.items()}
        results[drug] = dict(summaries=summaries, measured_log2=exact, forecasts=predictions, coverage=coverage)
        checks[drug] = digest
    return dict(drugs=results, source_sha256=checks, native_sha256=native_sha, tight_sha256=tight_sha,
                ktr_sha256=conditional_sha, empirical_sha256=gefitinib_sha, max_solver_rna_difference=difference)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    cli.add_argument('--ktr-sha',required=True)
    args=cli.parse_args()
    body=gzip.compress(json.dumps(score(args.directory,args.ktr_sha),sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    dest=ROOT/'results/lincs_mek_drug_response.json.gz'
    if dest.exists() and dest.read_bytes()!=body:
        raise ValueError('Different scored MEK challenge already exists')
    dest.write_bytes(body)
    print(sha256(body).hexdigest())
