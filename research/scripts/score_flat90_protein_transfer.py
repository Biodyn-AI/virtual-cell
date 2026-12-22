"""Compare identified whole-cell protein forecasts with McLean TMT and Gross RPPA."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET

from audit_myc_protein_per_rna_panel import reference_antibodies
from vhcell.ieg_protein import NATIVE_COLUMNS, read_observables

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ('ATR','EIF4EBP1','GRB2')
ACCESSIONS = {'ATR':'Q13535','EIF4EBP1':'Q13541','GRB2':'P62993'}


def score_models(measured, predictions):
    genes = sorted(measured)
    if not all(isfinite(fold) and fold>0 for fold in measured.values()):
        raise ValueError('Measured fold must be positive and finite')
    errors = {name:{g:abs(log2(estimate[g]/measured[g])) for g in genes}
              for name,estimate in {**predictions,'constant':dict.fromkeys(genes,1.)}.items()}
    return dict(n=len(genes), missing=sorted(set(TARGETS)-set(genes)), observed=measured, absolute_log2_error=errors,
                median_absolute_log2_error={n:median(v.values()) if v else None for n,v in errors.items()})


def native_birth_sources():
    table = csv.DictReader(read_observables(ROOT/'data/sparced/input_files/Observables.txt').splitlines(),delimiter='\t')
    terms = {g:set() for g in TARGETS}
    for row in table:
        for g in TARGETS:
            if float(row[NATIVE_COLUMNS[g]])>0:
                terms[g].add(row[''])
    xml = ET.parse(ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml')
    sources = {g:[] for g in TARGETS}
    for reaction in xml.iterfind('.//{*}reaction'):
        if not reaction.get('id').startswith('vTL'):
            continue
        products = {p.get('species') for p in reaction.iterfind('./{*}listOfProducts/{*}speciesReference')}
        for g in TARGETS:
            if products & terms[g]:
                modifiers = [s.get('species') for s in reaction.iterfind('./{*}listOfModifiers/{*}modifierSpeciesReference')]
                if [m for m in modifiers if m.startswith('m_')] != ['m_'+g]:
                    raise ValueError(f'Whole-cell observable also receives another translation source for {g}')
                sources[g].append(reaction.get('id'))
    if any(len(r)!=1 for r in sources.values()):
        raise ValueError('Expected one native gross source per observable')
    return sources


def analyze(forecasts, ms, rppa):
    import pandas as pd
    prior = json.loads((ROOT/'results/myc_assay_contexts.json').read_bytes())
    ms_pin = json.loads((ROOT/'results/myc_mclean_tmt_24h.json').read_bytes())['files']['gene']['sha256']
    inputs = {ms:ms_pin, **{rppa/n:prior['sha256'][n] for n in ('annotation.csv','gross_7.xlsx')}}
    if any(sha256(p.read_bytes()).hexdigest()!=digest for p,digest in inputs.items()):
        raise ValueError('Source assay changed')
    predictions, hashes = {1:{},24:{}}, {}
    predicted_rna = {}
    for name,path in forecasts.items():
        body = path.read_bytes()
        hashes[name] = sha256(body).hexdigest()
        run = json.loads(body)
        treated,vehicle = run['cases']
        if (run['preparation']['minutes']!=1080 or run['ligand']!='EGF' or
                run.get('rna_regulation',{}).get('profile','selected')!=name or run['expression_variant']!='myc_only' or
                [treated['dose_nM'],vehicle['dose_nM']]!=[1.56,0.] or
                any(c['minutes']!=[0,60,1440] or set(c['total_protein'])!=set(TARGETS) for c in run['cases'])):
            raise ValueError('Forecast scenario or protein coverage changed')
        predicted_rna[name] = {g:treated['RNA'][g]['nM'][-1]/vehicle['RNA'][g]['nM'][-1] for g in TARGETS}
        for index,hour in enumerate((1,24),start=1):
            predictions[hour][name] = {g:treated['total_protein'][g]['nmol'][index]/vehicle['total_protein'][g]['nmol'][index]
                                       for g in TARGETS}
    with (rppa/'annotation.csv').open() as stream:
        annotation = list(csv.DictReader(stream))
        antibodies = reference_antibodies(annotation)
    labels = {r['MDD_style'] for r in annotation if r['Symbols']=='EIF4EBP1' and r['Sites']=='NA'}
    if labels!={'4E-BP1','XBP-1'}:
        raise ValueError('Expected the two conflicting Gross total-protein labels for EIF4EBP1')
    matrix = pd.read_excel(rppa/'gross_7.xlsx',sheet_name='MDD_RPPA_Level3').set_index('antibody')
    if not matrix.index.is_unique:
        raise ValueError('Duplicate antibody abundances')
    with ms.open() as stream:
        proteins = [r for r in csv.DictReader(stream,delimiter='\t') if r['Index'] in TARGETS]
    assays = {}
    for hour, forecasts_at_hour in predictions.items():
        tmt, gross, ratios = {}, {}, {}
        for g in TARGETS:
            rows = [r for r in proteins if r['Index']==g]
            if len(rows)==1 and rows[0]['ProteinID']==ACCESSIONS[g]:
                tmt[g] = float(rows[0][f'egf_{hour}hr'])/float(rows[0][f'pbs_{hour}hr'])
            antibody = antibodies.get(g)
            if antibody in matrix.index:
                samples = {(s['replicate'],s['arm']):sid for sid,s in prior['gross_RPPA']['samples'].items() if s['hour']==hour}
                pairs = [float(matrix.at[antibody,samples[b,'EGF']]-matrix.at[antibody,samples[b,'PBS']]) for b in 'ABC']
                ratios[g] = [2**x for x in pairs]
                gross[g] = 2**median(pairs)
        assays[hour] = {'predictions':forecasts_at_hour,'McLean_TMT':score_models(tmt,forecasts_at_hour),
                        'Gross_RPPA':score_models(gross,forecasts_at_hour),'Gross_week_matched_folds':ratios}
        # The primary prespecified gene-only annotation is ambiguous for EIF4EBP1.
        # Profile the validated total 4E-BP1 reagent as a separate post hoc identity check.
        samples = {(s['replicate'],s['arm']):sid for sid,s in prior['gross_RPPA']['samples'].items() if s['hour']==hour}
        pairs = [2**float(matrix.at['4E-BP1',samples[b,'EGF']]-matrix.at['4E-BP1',samples[b,'PBS']]) for b in 'ABC']
        assays[hour]['Gross_4EBP1_reagent_sensitivity'] = dict(week_matched_folds=pairs,
            **score_models({'EIF4EBP1':median(pairs)},forecasts_at_hour))
    with gzip.open(ROOT/'results/native_rna_141_score.json.gz') as stream:
        mclean = json.load(stream)['genes']
    with gzip.open(ROOT/'results/flat90_gse152409_score.json.gz') as stream:
        gross_rna = json.load(stream)['genes']
    rna = dict(predicted=predicted_rna, McLean_training={g:2**mclean[g]['observed_log2'] for g in TARGETS},
               Gross={g:2**gross_rna[g]['observed_log2'][1] for g in TARGETS})
    return dict(reaction_sources=native_birth_sources(), hours=assays, RNA_fold_24h=rna, forecast_sha256=hashes,
                source_sha256={p.name:h for p,h in inputs.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('flat90','selected','ms','rppa','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    audit=analyze({'selected':args.selected,'flat90':args.flat90},args.ms,args.rppa)
    with args.output.open('x') as stream:
        json.dump(audit,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
