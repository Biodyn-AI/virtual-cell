"""Score held parental MCF10A RNA after verifying immutable model, sample and assay registrations."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from math import isfinite,log2
from pathlib import Path
import re
from statistics import mean

from extract_lincs_level3_wells import HEADER,NAME,SIZE,HashedInput,select_rows
from forecast_alpelisib_class_i import FIT,FOXO,PARENT,PLAN,forecast_path
from score_dusp6_gse282654 import median_ratio_factors
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_rheb_ljp005 import SOURCE,plate_measurements


def design_path(study):
    return RESULTS/f'alpelisib_{study.lower()}_design.json.gz'


def seal_path(study):
    return RESULTS/f'alpelisib_{study.lower()}_forecast_seal.json.gz'


def freeze(study):
    design=read_json(design_path(study));registered=set(design.get('stable',design.get('gene_to_entrez')))
    variants=['native'] if study=='Broad' else ['native','foxo']
    variants_sha={};errors={}
    for variant in variants:
        paths=[forecast_path(study,variant,k) for k in ('tight','standard')]
        tight,standard=map(read_json,paths)
        for trial in (tight,standard):
            require(trial['fit_sha256']==sha(FIT) and trial['plan_sha256']==sha(PLAN) and
                    trial['model_sha256']==(PARENT if variant=='native' else FOXO) and
                    trial['variant']==variant and trial['recipient']==study and len(trial['class_i_rates'])==29,
                    'Forecast source, catalytic roster or model identity differs')
        differences=[]
        for prep,scenario in tight['scenarios'].items():
            for arm,genes in scenario['log2_vs_vehicle'].items():
                require(set(genes)==registered,'Forecast roster mismatch')
                for gene,values in genes.items():
                    alt=standard['scenarios'][prep]['log2_vs_vehicle'][arm][gene]
                    require(len(values)==len(alt)==len(tight['minutes']) and values[0]==alt[0]==0.,'Wrong clocks')
                    differences.extend(abs(x-y) for x,y in zip(values,alt))
        errors[variant]=max(differences)
        require(errors[variant]<1e-5,'RNA tolerance sensitivity exceeds 1e-5 log2')
        variants_sha[variant]={p.name:sha(p) for p in paths}
    return dict(variants=variants_sha,max_solver_error_log2=errors,design_sha256=sha(design_path(study)),
                donor_sha256=sha(FIT),plan_sha256=sha(PLAN),forecast_scorer_sha256=sha(Path(__file__)))


def sum_salmon(rows):
    genes=defaultdict(lambda:[0.,0.]);transcripts=set()
    for row in rows:
        parts=row['Name'].split('|')
        require(len(parts)>=6 and parts[0] not in transcripts and re.fullmatch(r'ENSG[0-9]+(?:\.\d+)?(?:_PAR_Y)?',parts[1]),
                'Unknown gene identifier or duplicate transcript: '+row['Name'])
        transcripts.add(parts[0])
        gene=re.sub(r'\.\d+(?=_PAR_Y$|$)','',parts[1])
        quantities=[float(row['TPM']),float(row['NumReads'])]
        require(all(isfinite(x) and x>=0 for x in quantities),'Invalid Salmon estimate')
        genes[gene][0]+=quantities[0]
        genes[gene][1]+=quantities[1]
    return dict(genes),transcripts


def msk_effect(values,factors):
    require(len(values)==len(factors)==6 and min(factors)>0,'Expected three samples per arm')
    normalized=[x/f for x,f in zip(values,factors)]
    require(min(normalized)>0,'Undetected gene')
    return dict(pooled=log2(mean(normalized[3:])/mean(normalized[:3])),
                paired=[log2(normalized[3+i]/normalized[i]) for i in range(3)])


def panel_score(genes,observations,forecasts):
    selected=[g for g in genes if g in observations]
    require(selected,'No eligible genes in registered panel')
    errors={arm:{g:mean(abs(predicted[g][k]-observations[g][k]) for k in observations[g])
                 for g in selected} for arm,predicted in forecasts.items()}
    return dict(n=len(selected),genes=selected,mae={k:mean(v.values()) for k,v in errors.items()},
                improved_over_constant={k:sum(errors['constant'][g]-v[g]>.01 for g in selected) for k,v in errors.items()},
                gene_mae=errors)


def score_msk(directory,design):
    matrices=[];transcripts=None;qc=[]
    for sample in design['samples']:
        path=directory/sample['file']
        require(sha(path)==sample['sha256'],'Library changed: '+sample['gsm'])
        with gzip.open(path,'rt') as stream:
            matrix,identities=sum_salmon(csv.DictReader(stream,delimiter='\t'))
        if transcripts is None:
            transcripts=identities
        require(identities==transcripts and (not matrices or matrix.keys()==matrices[0].keys()),'Different transcriptome')
        tpm=sum(x[0] for x in matrix.values());require(abs(tpm-1e6)<10,'Transcript TPM mass differs')
        qc.append(dict(gsm=sample['gsm'],genes=len(matrix),transcripts=len(identities),total_TPM=tpm,
                       estimated_fragments=sum(x[1] for x in matrix.values())))
        matrices.append(matrix)
    factors={};positives={}
    for i,assay in enumerate(('TPM','estimated_counts')):
        rows=[[m[g][i] for m in matrices] for g in matrices[0]]
        factors[assay]=median_ratio_factors(rows)
        positives[assay]=sum(min(r)>0 for r in rows)
    measured={};ineligible={}
    for gene,stable in design['stable'].items():
        if stable not in matrices[0]:
            ineligible[gene]=dict(reason='absent_stable_id',stable=stable)
            continue
        tpm,counts=map(list,zip(*(m[stable] for m in matrices)))
        if min(counts)<10 or min(tpm)<=0:
            ineligible[gene]=dict(reason='below_detection',estimated_counts=counts,TPM=tpm)
            continue
        measured[gene]=dict(TPM=tpm,estimated_counts=counts,primary=msk_effect(tpm,factors['TPM']),
            count_sensitivity=msk_effect(counts,factors['estimated_counts']),unscaled_TPM=msk_effect(tpm,[1.]*6))
    predictions={'constant':{g:{'4h':0.} for g in measured}}
    for variant in ('native','foxo'):
        forecast=read_json(forecast_path('MSK',variant,'tight'))
        for prep,scenario in forecast['scenarios'].items():
            for arm in ('one_uM_anchor','A66_anchor'):
                values=scenario['log2_vs_vehicle'][arm]
                predictions[f'{variant}_{prep}_{arm}']={g:{'4h':values[g][-1]} for g in measured}
    scores={}
    for assay in ('primary','count_sensitivity','unscaled_TPM'):
        obs={g:{'4h':r[assay]['pooled']} for g,r in measured.items()}
        scores[assay]={p:panel_score(genes,obs,predictions) for p,genes in design['panels'].items() if set(genes)&obs.keys()}
    return dict(libraries=qc,reference_sha256=sha256('\n'.join(sorted(transcripts)).encode()).hexdigest(),factors=factors,
                positive_in_all_libraries=positives,observed=measured,ineligible=ineligible,predictions=predictions,scores=scores)


def score_broad(directory,design):
    identities={str(e):g for g,e in design['gene_to_entrez'].items()}
    with (directory/NAME).open('rb') as source:
        compressed=HashedInput(source)
        with gzip.GzipFile(fileobj=compressed) as stream:
            require(sha256(b''.join(stream.readline() for _ in range(14))).hexdigest()==HEADER,'Changed June header')
            selected,records,landmarks=select_rows(stream,22268,78980,identities,design['columns'])
        require(compressed.size==SIZE and compressed.sha256.hexdigest()==SOURCE and landmarks==978,'Wrong original matrix')
    well_values={identities[e]:w for e,w in selected.items()}
    measured={g:plate_measurements(design['wells'],values) for g,values in well_values.items()}
    forecast=read_json(forecast_path('Broad','native','tight'))
    curves=forecast['scenarios']['half']['log2_vs_vehicle']
    observed={};predictions={};scores={}
    for drug in ('alpelisib','buparlisib','GDC-0941'):
        obs={g:{k:r['observed'] for k,r in v[drug].items()} for g,v in measured.items()}
        variants={'constant':'vehicle','dose_curve':None,'fixed_1uM':'one_uM_anchor','A66':'A66_anchor'}
        if drug!='alpelisib':
            variants['pan_complete']='complete_block'
        forecasts={v:{g:{} for g in obs} for v in variants}
        for gene,conditions in obs.items():
            for key in conditions:
                hour,dose=map(float,key.split(':'));idx=forecast['minutes'].index(60*hour)
                for arm,source_arm in variants.items():
                    f=source_arm or f'dose_{dose:g}'
                    forecasts[arm][gene][key]=curves[f][gene][idx]
        drug_scores={}
        for subset in ['near_donor','all','3h','24h']:
            restricted={g:{k:v for k,v in values.items() if subset=='all' or
                        (subset=='near_donor' and float(k.split(':')[1])==1.11) or k.split(':')[0]+'h'==subset}
                        for g,values in obs.items()}
            drug_scores[subset]={p:panel_score(genes,restricted,forecasts) for p,genes in design['panels'].items()}
        observed[drug]=obs;predictions[drug]=forecasts;scores[drug]=drug_scores
    return dict(source_sha256=SOURCE,source_sha512=compressed.sha512.hexdigest(),rows=records,wells=well_values,
                physical_plate_contrasts=measured,observed=observed,predictions=predictions,scores=scores)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=('MSK','Broad'));parser.add_argument('action',choices=('seal','score'))
    parser.add_argument('--directory',type=Path);parser.add_argument('--expected-seal')
    args=parser.parse_args();seal=seal_path(args.study)
    if args.action=='seal':
        save(seal,freeze(args.study))
    else:
        require(args.expected_seal and sha(seal)==args.expected_seal and read_json(seal)==freeze(args.study),
                'Held score requires exact archived registration and forecasts')
        scores={'MSK':score_msk,'Broad':score_broad}[args.study](args.directory,read_json(design_path(args.study)))
        save(RESULTS/f'alpelisib_{args.study.lower()}_held_score.json.gz',dict(seal_sha256=sha(seal),**scores))
