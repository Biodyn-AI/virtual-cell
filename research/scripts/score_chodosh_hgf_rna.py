"""Register and score the four-hour Chodosh HGF dose–RNA experiment."""
import argparse
import csv
import gzip
import re
from collections import defaultdict
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

MATRIX = 'GSE52096_series_matrix.txt.gz'
ANNOTATION = 'GPL17889_hugene20st_Hs_ENTREZG_desc.annot.txt.gz'
CEL = 'GSE52096_RAW.tar'
SOURCE_IDS = {
    MATRIX:'3fcc76ecfb9e4f0594fb7929ef6ffe2fea2f0487f948c6b4745de25bb85820d6',
    ANNOTATION:'977c87ec0c20bbf73f222fbcfa5f337b6a66b2d8947015c436bd232f56545c93',
    CEL:'06b0a408345d85a8f0269e389f345b47da9a6437ba1527d48bfb5d0265369143'}
REGISTRATION = RESULTS/'chodosh_hgf_rna_enrollment.json'
PLAN = ROOT/'docs/HGF_SIGNAL_TO_RNA_TRANSFER_PLAN.md'


def enroll(source):
    """Read only sample-level metadata and the gene definition file before release."""
    import tarfile
    for name,digest in SOURCE_IDS.items():
        require(sha(source/name)==digest,'Changed source '+name)
    roster_path = RESULTS/'flat90_gupta_stock_freeze.json'
    mapping_path = RESULTS/'flat90_amit_registration.json.gz'
    roster, previous = read_json(roster_path),read_json(mapping_path)
    entrez = {**previous['entrez'],'DUSP6':'1848','MYC':'4609'}
    require(set(previous['entrez'])==set(roster['target_ids']) and len(entrez)==91,'RNA target identity changed')
    require(len(set(entrez.values()))==91,'Two targets share an Entrez ID')
    definitions = defaultdict(list)
    with gzip.open(source/ANNOTATION,'rt') as annotated:
        for probe,identifier in csv.reader(annotated,delimiter='\t'):
            require(identifier.isdigit() and probe==identifier+'_at','Unexpected Brainarray Entrez mapping')
            definitions[identifier].append(probe)
    require(len(definitions)==24092 and all(len(v)==1 for v in definitions.values()),'Non-unique Entrez feature definitions')
    probes = {definitions[identifier][0]:gene for gene,identifier in entrez.items() if identifier in definitions}
    metadata = {}
    with gzip.open(source/MATRIX,'rt') as series:
        for row in csv.reader(series,delimiter='\t'):
            if row==['!series_matrix_table_begin']:
                break
            if row and row[0] in ('!Sample_title','!Sample_geo_accession','!Sample_platform_id','!Sample_data_processing'):
                require(row[0] not in metadata,'Duplicate sample metadata')
                metadata[row[0]]=row[1:]
    ids,titles=metadata['!Sample_geo_accession'],metadata['!Sample_title']
    require(len(ids)==len(set(ids))==len(titles)==24 and set(metadata['!Sample_platform_id'])=={'GPL17889'}
            and set(metadata['!Sample_data_processing'])=={'RMA'},'Wrong study design or scale')
    groups = defaultdict(dict)
    for accession,title in zip(ids,titles):
        match=re.fullmatch(r'hgf_(0|1|3|7\.5|15|30)ng_replicate_([1-4])',title)
        require(match is not None,'Unregistered treatment '+title)
        dose,replicate=match.groups()
        require(replicate not in groups[dose],'Duplicate dose/replicate')
        groups[dose][replicate]=accession
    require(len(groups)==6 and all(set(v)==set('1234') for v in groups.values()),'Incomplete dose arm')
    with tarfile.open(source/CEL,'r') as tar:
        files=[p for p in tar.getnames() if p.endswith('.CEL.gz')]
    require(len(files)==24 and {p.split('_')[0] for p in files}==set(ids),'Raw CEL mismatch')
    panels={'all':roster['target_ids'],'persistent':roster['repeat_misses'],'MYC':['MYC'],'DUSP6':['DUSP6']}
    return dict(study='GSE52096',hours=4,scale='deposited gene-level RMA log2',
                sample_order=ids,groups={d:[v[k] for k in '1234'] for d,v in groups.items()},
                panels=panels,entrez=entrez,probe_to_symbol=probes,
                unmeasured=sorted(set(entrez)-set(probes.values())),
                annotation_features=len(definitions),cel_members=files,source_sha256=SOURCE_IDS,
                detection='Every deposited feature maps to a numeric Entrez gene. No negative-control RMA distribution.',
                plan_sha256=sha(PLAN),mapping_sha256=sha(mapping_path),roster_sha256=sha(roster_path))


def read_registered_matrix(path,enrollment):
    """Map named physical columns and one registered Entrez feature to each target."""
    samples,probes=enrollment['sample_order'],enrollment['probe_to_symbol']
    values={}
    with gzip.open(path,'rt') as stream:
        reader=csv.reader(stream,delimiter='\t')
        for row in reader:
            if row==['!series_matrix_table_begin']:
                break
        require(next(reader,None)==['ID_REF',*samples],'Series matrix columns changed')
        for row in reader:
            if row==['!series_matrix_table_end']:
                break
            require(len(row)==len(samples)+1,'Incomplete physical sample row')
            gene=probes.get(row[0])
            if gene:
                require(gene not in values,'Duplicate registered gene feature '+gene)
                signals=list(map(float,row[1:]))
                require(all(map(isfinite,signals)),'Nonfinite expression for '+gene)
                values[gene]=dict(zip(samples,signals))
        else:
            raise ValueError('Missing matrix terminator')
    require(set(values)==set(probes.values()),'A registered gene is absent from the released matrix')
    return values


def compare_panel(observed,forecasts,genes):
    by_gene,by_dose={},{}
    directions=dict(concordant=0,opposite=0,observed_neutral=0,predicted_neutral=0)
    for gene in genes:
        errors=[]
        for dose,vector in observed.items():
            y,p=vector[gene],forecasts[dose][gene]
            errors.append(abs(y-p))
            if abs(y)<=1e-10:
                directions['observed_neutral']+=1
            elif abs(p)<=1e-10:
                directions['predicted_neutral']+=1
            else:
                directions['concordant' if y*p>0 else 'opposite']+=1
        by_gene[gene]=mean(errors)
    for dose,vector in observed.items():
        by_dose[dose]=mean(abs(vector[g]-forecasts[dose][g]) for g in genes)
    wins=sum(error+1e-6<mean(abs(v[g]) for v in observed.values()) for g,error in by_gene.items())
    return dict(genes=len(genes),mae=mean(by_gene.values()),by_gene_mae=by_gene,by_dose_mae=by_dose,
                gene_wins_vs_constant=wins,direction_counts=directions)


def dose_ordering(observed,forecast,genes):
    """Compare all pairs of positive doses without interpreting dose-label mass as a concentration."""
    doses=sorted(observed,key=float)
    by_gene={}; endpoints={}
    for gene in genes:
        counts=dict(concordant=0,opposite=0,observed_neutral=0,predicted_neutral=0)
        for low,high in combinations(doses,2):
            measured=observed[high][gene]-observed[low][gene]
            predicted=forecast[high][gene]-forecast[low][gene]
            if abs(measured)<=1e-10:
                counts['observed_neutral']+=1
            elif abs(predicted)<=1e-10:
                counts['predicted_neutral']+=1
            else:
                counts['concordant' if measured*predicted>0 else 'opposite']+=1
        by_gene[gene]=counts
        endpoints[gene]=dict(measured=observed[doses[-1]][gene]-observed[doses[0]][gene],
                             predicted=forecast[doses[-1]][gene]-forecast[doses[0]][gene])
    pooled={k:sum(counts[k] for counts in by_gene.values()) for k in next(iter(by_gene.values()))}
    return dict(pooled=pooled,by_gene=by_gene,highest_minus_lowest=endpoints)


def score_arrays(enrollment,rows,predictions):
    groups=enrollment['groups']
    registered=set().union(*enrollment['panels'].values())
    require(set(predictions)==set(groups)-{'0'} and set(rows)<=registered,
            'Forecast dose grid or target panel differs')
    forecast_sets={'constant':{d:{g:0. for g in rows} for d in predictions}}
    for arm in ('nominal','fitted'):
        forecast_sets[arm]={d:{g:v[arm][g] for g in rows} for d,v in predictions.items()}
    panels={name:[g for g in genes if g in rows] for name,genes in enrollment['panels'].items()}
    require(all(panels.values()),'An entire registered panel is missing')

    def summarize(omit_control=None,omit_treated=None):
        # Every dose is independently contrasted with the same four zero-HGF cultures.
        selected={d:[s for i,s in enumerate(v) if i!=(omit_control if d=='0' else omit_treated)] for d,v in groups.items()}
        baseline={g:mean(measures[s] for s in selected['0']) for g,measures in rows.items()}
        observed={d:{g:mean(measures[s] for s in samples)-baseline[g] for g,measures in rows.items()}
                  for d,samples in selected.items() if d!='0'}
        scores={name:{arm:compare_panel(observed,forecast,genes) for arm,forecast in forecast_sets.items()}
                for name,genes in panels.items()}
        return dict(samples=selected,observed=observed,panels=scores)

    primary=summarize()
    ranking={name:{arm:dose_ordering(primary['observed'],f,genes) for arm,f in forecast_sets.items()}
             for name,genes in panels.items()}
    # Cross all four control and treated omissions. Replicate numbers index omissions
    # across doses and do not assert paired culture blocks.
    omissions={f'control{c+1}_treated{t+1}':summarize(c,t) for c in range(4) for t in range(4)}
    return dict(primary=primary,ordinal_dose_response=ranking,omit_one_per_arm=omissions,
                physical_log2_expression=rows,forecast_log2=predictions)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('enroll','score'))
    cli.add_argument('source',type=Path)
    cli.add_argument('--forecast',type=Path)
    cli.add_argument('--forecast-sha')
    cli.add_argument('--enrollment-sha')
    args=cli.parse_args()
    if args.phase=='enroll':
        save(REGISTRATION,enroll(args.source))
        return
    require(args.enrollment_sha and sha(REGISTRATION)==args.enrollment_sha,'Unsigned study enrollment')
    require(args.forecast and args.forecast_sha and sha(args.forecast)==args.forecast_sha,'Unsigned forecast')
    registered=read_json(REGISTRATION)
    require(registered==enroll(args.source),'Enrollment or source changed')
    forecast=read_json(args.forecast)
    require(forecast['grade']=='tight' and forecast['withdrawal_hours']==18 and forecast['roster_sha256']==registered['roster_sha256'],
            'Wrong deprivation or physical target panel')
    clock=forecast['minutes'].index(240)
    predictions={d:{arm:{g:curve[clock] for g,curve in record['rna_log2_vs_vehicle'].items()}
                    for arm,record in forecast['HGF_ng_ml'][d].items()} for d in registered['groups'] if d!='0'}
    scored=score_arrays(registered,read_registered_matrix(args.source/MATRIX,registered),predictions)
    scored.update(forecast_sha256=args.forecast_sha,enrollment_sha256=args.enrollment_sha,scorer_sha256=sha(Path(__file__)))
    save(RESULTS/'chodosh_hgf_rna_score.json.gz',scored)


if __name__=='__main__':
    main()
