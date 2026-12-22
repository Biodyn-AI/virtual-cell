"""Recalculate the registered E-MTAB-9881 RNA losses from both complete gene matrices."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1]/'results'
RUNS = [f'ERR{i}' for i in range(4970268,4970280)]
MINUTES = [0,30,90,180]
TITLES = [f'NT1_{t:03d}min_rep{r}' for t in MINUTES for r in (1,2)]+[f'NT2_{t:03d}min_rep1' for t in MINUTES]
ARMS = {'parent':'flat90_nuclear_proxy_parent','turnover':'flat90_nuclear_proxy_candidate',
        'joint':'flat90_nuclear_proxy_synthesis','foxo3_suppression':'flat90_nuclear_proxy_foxo3',
        'foxo3_clearance':'flat90_nuclear_proxy_foxo3_turnover','pol2':'pol2_transient_carrera'}
PINS = {'flat90_gupta_stock_freeze.json':'28f3c3df4d156a926ad97b55a3746138762d4b7203694bd9382969a9c7badb11',
        'flat90_gupta_pol2_addendum.json':'fc5ec855dbdd29bdd4f0b886662cca6d6530c1a9768a64d78d5afe7c96f48918',
        'pol2_transient_promoter_fit.json.gz':'cb0b57d5158803eb2d00225fde1ad7a25e5447af815767bb8f3e5678da490526'}
SIGN_EPSILON = 1e-10


def document(path,expected=None):
    body = path.read_bytes()
    if expected is not None and sha256(body).hexdigest()!=expected:
        raise ValueError('Wrong registered file identity for '+str(path))
    return json.loads(gzip.decompress(body) if path.suffix=='.gz' else body)


def load_matrix(path):
    with gzip.open(path,'rt',newline='') as stream:
        rows = csv.reader(stream,delimiter='\t')
        if next(rows)!=['ensembl_gene_id',*RUNS]:
            raise ValueError('Incomplete or reordered run columns')
        ids,values = [],[]
        for gene,*fields in rows:
            if not gene or len(fields)!=len(RUNS):
                raise ValueError('Malformed complete gene matrix')
            ids.append(gene)
            values.append([float(x) for x in fields])
    numbers = np.asarray(values)
    if not ids or len(ids)!=len(set(ids)) or not np.isfinite(numbers).all() or (numbers<0).any():
        raise ValueError('Duplicate gene, empty matrix or invalid measurement')
    return ids,numbers


def median_log_scales(values):
    # A zero in any library excludes that gene only from size-factor construction.
    use = values[(values>0).all(axis=1)]
    if not len(use):
        raise ValueError('No complete positive genes for normalization')
    logs = np.log(use)
    return np.exp(np.median(logs-logs.mean(axis=1,keepdims=True),axis=0))


def design_contrasts(matrix,scales):
    scaled = matrix/scales
    paired = scaled[:,:8].reshape(len(matrix),4,2)
    def relative(values):
        with np.errstate(invalid='ignore',divide='ignore'):
            curve = np.log2(values/values[:,[0]])
        curve[~np.isfinite(curve)] = np.nan
        return curve
    views = {'NT1':relative(paired.mean(axis=2)), 'NT2':relative(scaled[:,8:]),
             'NT1_rep1':relative(paired[:,:,0]), 'NT1_rep2':relative(paired[:,:,1])}
    views['guide_balanced'] = (views['NT1']+views['NT2'])/2
    return views


def losses(measured,predicted):
    eligible = np.isfinite(measured).all(axis=1)
    observed,forecast = measured[eligible],predicted[eligible]
    if not np.isfinite(forecast).all():
        raise ValueError('A scored forecast is undefined')
    gene_errors = abs(forecast-observed).mean(axis=1)
    gains = abs(observed).mean(axis=1)-gene_errors
    # Do not turn floating-point residuals at one-fold into up/down predictions.
    observed_sign = np.where(abs(observed)<=SIGN_EPSILON,0,np.sign(observed))
    forecast_sign = np.where(abs(forecast)<=SIGN_EPSILON,0,np.sign(forecast))
    return dict(n=len(gene_errors),mae=float(gene_errors.mean()) if len(gene_errors) else None,
                gain_vs_constant=float(gains.mean()) if len(gains) else None,won=int((gains>0).sum()),
                endpoints=observed.size,correct_direction_endpoints=int(((observed_sign==forecast_sign)&(observed_sign!=0)).sum()),
                opposite_direction_endpoints=int((observed_sign*forecast_sign<0).sum()),
                neutral_forecast_endpoints=int((forecast_sign==0).sum()),neutral_observed_endpoints=int((observed_sign==0).sum()))


def fixed_forecasts():
    seal,addendum,fit = [document(RESULTS/k,v) for k,v in PINS.items()]
    if seal['accessions']!=RUNS or seal['sample_titles']!=TITLES or seal['minutes']!=MINUTES:
        raise ValueError('Registered design differs')
    roster = sorted(seal['target_ids'])
    predictions = {'constant':np.zeros((len(roster),4))}
    digests = {**seal['sha256_predictions'],'pol2':fit['carrera_sha256']}
    for arm,stem in ARMS.items():
        forecast = document(RESULTS/(stem+'.json.gz'),digests[arm])
        if (forecast['series'],forecast['dose_nM'],forecast['withdrawal_h'],forecast['reference'],forecast['minutes'])!=(
                'E-MTAB-9881',3.12,48,'own T0',MINUTES) or set(forecast['genes'])!=set(roster):
            raise ValueError('Incorrect treatment, endpoint or gene panel for '+arm)
        stock = np.array([forecast['genes'][g]['mature_fold'] for g in roster])
        if stock.shape!=(len(roster),4) or not np.isfinite(stock).all() or (stock<=0).any() or (stock[:,0]!=1).any():
            raise ValueError('Incorrect mature RNA fold for '+arm)
        predictions[arm] = np.log2(stock)
    empirical = document(RESULTS/'foxo3_clearance_bounds.json.gz',seal['sha256_foxo3_empirical'])['external_empirical']
    pulse = document(RESULTS/'foxo3_pol2_pulse_forecast.json.gz',addendum['donor_sha256'])
    if pulse['primary_log2']!=addendum['primary_log2'] or any((p['gene'],p['minutes'],p['series'])!=(
            'FOXO3',MINUTES,'E-MTAB-9881') for p in (pulse,empirical)):
        raise ValueError('Targeted comparator refers to an incorrect endpoint')
    for arm,row in [('four_study_empirical',empirical['mean_log2']),('pulse',pulse['primary_log2'])]:
        values = np.full((len(roster),4),np.nan)
        values[roster.index('FOXO3')] = row
        predictions[arm] = values
    direct = {'turnover':['ATM','BRAF','PIK3CB'],'joint':['ATM','BRAF','MAP2K2','MDM2','PIK3CB'],
              'foxo3':['FOXO3'],'pol2':sorted(fit['edits'])}
    return seal,roster,predictions,direct,pulse


def verify_metric(ours,theirs):
    for field in ('n','won','mae','gain_vs_constant'):
        a,b = ours[field],theirs[field]
        if a is None or b is None:
            if a!=b:
                raise ValueError('Independent eligibility disagreement in '+field)
        elif not np.isclose(a,b,rtol=1e-10,atol=2e-12):
            raise ValueError(f'Independent score disagreement in {field}: {a} vs {b}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--output',type=Path,default=RESULTS/'carrera_independent_score_review.json.gz')
    args = cli.parse_args()
    seal,roster,predictions,direct,pulse = fixed_forecasts()
    manifest = document(args.work/'gene-matrix-manifest.json')
    if (manifest['study']!='E-MTAB-9881' or manifest['accessions']!=RUNS or manifest['titles']!=TITLES or
            set(manifest['library_abundance_sha256'])!=set(RUNS) or manifest['index_metadata_sha256']!=seal['sha256_index_metadata']):
        raise ValueError('Missing complete-library identity')
    matrices = {}
    for filename in ('estimated_fragment_counts.tsv.gz','transcript_summed_TPM.tsv.gz'):
        path = args.work/filename
        if sha256(path.read_bytes()).hexdigest()!=manifest['table_sha256'][filename]:
            raise ValueError('Matrix digest differs for '+filename)
        matrices[filename] = load_matrix(path)
    ids,counts = matrices['estimated_fragment_counts.tsv.gz']
    tpm_ids,tpm = matrices['transcript_summed_TPM.tsv.gz']
    if tpm_ids!=ids or len(ids)!=manifest['genes']:
        raise ValueError('Genome-wide matrices have different gene rows')
    index = {g:i for i,g in enumerate(ids)}
    def targets(matrix):
        return np.array([matrix[index[seal['target_ids'][g]]] if seal['target_ids'][g] in index else [np.nan]*12 for g in roster])
    tpm_targets,count_targets = targets(tpm),targets(counts)
    eligible = [g for g,v in zip(roster,count_targets) if (v>=10).all()]
    panels = {'primary':eligible,'repeat_misses':[g for g in seal['repeat_misses'] if g in eligible],
              'FOXO3':[g for g in eligible if g=='FOXO3'],'positive_means':roster}
    panels.update({'edits_'+arm:[g for g in genes if g in eligible] for arm,genes in direct.items()})
    selections = {name:[roster.index(g) for g in genes] for name,genes in panels.items()}
    official_paths = {'stock':'flat90_gupta_stock_score.json.gz','pulse':'flat90_gupta_pol2_score.json','pol2':'pol2_transient_carrera_transfer.json.gz'}
    official = {k:document(RESULTS/v) for k,v in official_paths.items()}
    stock = official['stock']
    stock_sha = sha256((RESULTS/official_paths['stock']).read_bytes()).hexdigest()
    pol2_sha = sha256((RESULTS/(ARMS['pol2']+'.json.gz')).read_bytes()).hexdigest()
    if (official['pulse']['score_sha256']!=stock_sha or official['pulse']['secondary_freeze_sha256']!=PINS['flat90_gupta_pol2_addendum.json']
            or official['pol2']['original_score_sha256']!=stock_sha or official['pol2']['frozen_prediction_sha256']!=pol2_sha):
        raise ValueError('Secondary score records refer to different inputs')
    if (stock['freeze_sha256']!=PINS['flat90_gupta_stock_freeze.json'] or set(stock['genes'])!=set(roster)
            or set(stock['groups']['primary'])!=set(eligible)
            or any(stock['library_sources'][run]['abundance_sha256']!=manifest['library_abundance_sha256'][run] for run in RUNS)):
        raise ValueError('Original score uses a different data release or target set')
    for i,gene in enumerate(roster):
        for field,row in [('estimated_counts',count_targets[i]),('tpm',tpm_targets[i])]:
            previous = stock['genes'][gene][field]
            if previous is None and np.isnan(row).all():
                continue
            if not np.array_equal(row,previous):
                raise ValueError('Matrix differs from reported abundance for '+gene)
    review = dict(study=manifest['study'],minutes=MINUTES,manifest_sha256=sha256((args.work/'gene-matrix-manifest.json').read_bytes()).hexdigest(),
                  table_sha256=manifest['table_sha256'],frozen_models=ARMS,registered_sources=PINS,panels=panels,
                  sign_neutral_abs_log2_at_most=SIGN_EPSILON,official_sha256={k:sha256((RESULTS/v).read_bytes()).hexdigest() for k,v in official_paths.items()},
                  summary={},by_minute={},genes={},verified_metric_records=0)
    for method,matrix,scales in [('primary',tpm_targets,median_log_scales(tpm)),
                                 ('estimated_counts',count_targets,median_log_scales(counts)),('unscaled_TPM',tpm_targets,np.ones(12))]:
        np.testing.assert_allclose(scales,stock['summary'][method]['size_factors'],atol=2e-12,rtol=1e-10)
        for guide,observed in design_contrasts(matrix,scales).items():
            official_view = stock['summary'][method]['variants'][guide]
            combined = review['summary'].setdefault(method,{}).setdefault(guide,{})
            for panel,which in selections.items():
                combined[panel] = {}
                for name,cols in [('across_post_EGF',[1,2,3]),('30',[1]),('90',[2]),('180',[3])]:
                    measurement = observed[np.ix_(which,cols)]
                    for arm,trajectory in predictions.items():
                        if arm in ('four_study_empirical','pulse') and panel!='FOXO3':
                            continue
                        metric = losses(measurement,trajectory[np.ix_(which,cols)])
                        if name=='across_post_EGF':
                            combined[panel][arm] = metric
                        elif method=='primary' and guide=='guide_balanced':
                            review['by_minute'].setdefault(panel,{}).setdefault(name,{})[arm] = metric
                        expected = []
                        if panel in official_view:
                            record = official_view[panel]
                            reported = record[name] if name=='across_post_EGF' else record['by_minute'][name]
                            if arm in reported:
                                expected.append(reported[arm])
                        if arm=='pulse':
                            pulse_view = official['pulse']['sensitivity'][method][guide]
                            expected.append(pulse_view[name] if name=='across_post_EGF' else pulse_view['by_minute'][name])
                        if arm in ('pol2','parent','constant') and panel in ('primary','edits_pol2','repeat_misses') and name=='across_post_EGF':
                            p = {'primary':'all','edits_pol2':'changed','repeat_misses':'persistent_misses'}[panel]
                            expected.append(official['pol2']['summary'][method][guide][p]['candidate' if arm=='pol2' else arm])
                        for reference in expected:
                            verify_metric(metric,reference)
                            review['verified_metric_records'] += 1
            if method=='primary':
                for i,gene in enumerate(roster):
                    previous = stock['genes'][gene]['observed']
                    if previous is not None:
                        np.testing.assert_allclose(observed[i],np.asarray(previous[guide],dtype=float),equal_nan=True,rtol=1e-10,atol=2e-12)
                    if guide=='guide_balanced':
                        review['genes'][gene] = dict(eligible=gene in eligible,
                            observed_log2=[float(v) if np.isfinite(v) else None for v in observed[i]],
                            models={arm:losses(observed[[i],1:],curve[[i],1:]) for arm,curve in predictions.items()
                                    if gene=='FOXO3' or arm not in ('four_study_empirical','pulse')})
                if guide=='guide_balanced' and 'FOXO3' in eligible:
                    foxo = observed[[roster.index('FOXO3')],1:]
                    curve_errors = [losses(foxo,np.asarray(case['stock_log2'])[None,1:])['mae'] for case in pulse['scenarios']]
                    review['unselected_FOXO3_pulse_sensitivity'] = dict(n=len(curve_errors),mae_range=[min(curve_errors),max(curve_errors)],
                            below_constant=int(sum(v<abs(foxo).mean() for v in curve_errors)))
    body = gzip.compress(json.dumps(review,sort_keys=True,allow_nan=False).encode(),mtime=0)
    if args.output.exists() and args.output.read_bytes()!=body:
        raise ValueError('A different review is already saved at '+str(args.output))
    args.output.write_bytes(body)
    print(len(eligible),'eligible genes;',review['verified_metric_records'],'checked metric records')


if __name__=='__main__':
    main()
