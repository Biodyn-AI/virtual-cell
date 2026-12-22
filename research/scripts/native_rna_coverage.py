"""Freeze and then score all native MCF10A RNAs in the 24-hour EGF/PBS experiment."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.broad_rna_promoters import PANEL
from score_dusp6_gse282654 import COUNTS_URL, HEADER, MAX_COMPRESSED, SELECTED_COLUMNS, score_csv, unpack_counts

RESULTS = ROOT/'results'
ARMS = ('selected','pooled_promoters','erk_gene_gain','mixed_promoters')
FORECAST = RESULTS/'native_rna_141_forecast.json.gz'
SCORE = RESULTS/'native_rna_141_score.json.gz'
SPECIES = ROOT/'data/sparced/input_files/Species.txt'
SPECIES_SHA = '7761c0ba305960908dbf7ff768c95750d177b8de49e915f1ef644af73b9914e8'


def read(path):
    payload=path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix=='.gz' else payload)


def write(path,record):
    body=json.dumps(record,separators=(',',':'),allow_nan=False).encode()
    with path.open('xb') as stream:
        stream.write(gzip.compress(body,mtime=0))


def planned_fold(initial,control,treated):
    values=(initial,control,treated)
    if not all(math.isfinite(v) and v>=-1e-14 for v in values):
        raise ValueError('Invalid native RNA concentration')
    for name,value in zip(('initial','control','treated'),values):
        if value <= 1e-14:
            return None, name+'_RNA_below_resolution'
    return treated/control,None


def source_identifiers():
    body=SPECIES.read_bytes()
    if sha256(body).hexdigest()!=SPECIES_SHA:
        raise ValueError('RNA source annotations changed')
    rows=[r for r in csv.DictReader(io.StringIO(body.decode()),delimiter='\t') if r['species'].startswith('m_')]
    symbols={r['species'][2:]:r['Annotation_ENSEMBL'] for r in rows}
    shared={i:sorted(g for g,v in symbols.items() if v==i) for i in set(symbols.values())
            if sum(v==i for v in symbols.values())>1}
    expected_shared={'ENSG00000124762':['CDK6','CDKN1A'], 'ENSG00000146648':['EGFR','EGFRvIII']}
    if (len(rows)!=len(symbols) or len(symbols)!=141 or shared!=expected_shared
            or any(r['Annotation_HGNC']!=r['species'][2:] or not r['Annotation_ENSEMBL'].startswith('ENSG') for r in rows)):
        raise ValueError('Invalid one-to-one native RNA annotations')
    return symbols


def arm_forecast(arm):
    import numpy as np
    from fit_erk_rna_response import background, solve
    from vhcell.broad_rna_promoters import build_broad_rna_sbml
    from vhcell.erk_rna_response import apply_erk_rna_response
    from vhcell.mixed_rna_promoters import mixed_rna_sbml
    from vhcell.preincubation import preincubate,add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    from predict_egf_glycolysis import scaled
    ids=source_identifiers()
    prior=read(RESULTS/'broad_rna_promoter_forecast_24h_egf.json.gz')
    selected=background()
    p=read(RESULTS/'broad_rna_promoter_fit.json')['parameters']
    gains=read(RESULTS/'erk_broad_rna_fit.json')['gains']
    if arm=='selected':
        model=selected
    elif arm=='pooled_promoters':
        model,_=build_broad_rna_sbml(selected,**p)
    elif arm=='erk_gene_gain':
        model=apply_erk_rna_response(selected,gains)
        prior=read(RESULTS/'erk_broad_gse282654.json')
    else:
        model=mixed_rna_sbml(selected,gains,**p)
        prior=read(RESULTS/'mixed_broad_gse282654.json.gz')
    rhs=ConcentrationRHS(model,{n:0. for n in LIGANDS})
    if {s[2:] for s in rhs.species if s.startswith('m_')}!=set(ids):
        raise ValueError('Source annotation and SBML RNA inventory disagree')
    previous={}
    for rtol in (1e-9,1e-11):
        # Preserve each arm's earlier prep evaluation schedule exactly. Both
        # select the 18-hour state and the long branch merely extends the solver.
        longer=arm in ('selected','pooled_promoters')
        prep=preincubate(rhs,(48 if longer else 18)*3600,rtol=rtol,atol=1e-14,
                         sample_seconds=(18*3600,24*3600) if longer else ())
        initial=prep.y[:,1]
        matrices={'initial':initial}
        for name,dose in [('EGF',1.56),('PBS',0.)]:
            start=add_ligand_bolus(rhs.species,initial,'E',dose)
            matrices[name]=solve(rhs,start,[0,1440],rtol).y
        if previous:
            errors={n:scaled(np,previous[n],v,1e-9) for n,v in matrices.items()}
            if max(errors.values())>1:
                raise ValueError('Precision failure '+str(errors))
        previous=matrices
    stocks={}
    for gene in ids:
        i=rhs.species.index('m_'+gene)
        initial,control,treated=[float(x) for x in (matrices['initial'][i],matrices['PBS'][i,-1],matrices['EGF'][i,-1])]
        fold,reason=planned_fold(initial,control,treated)
        stocks[gene]=[initial,control,treated,fold,reason]
    discrepancy=max(abs(math.log2(stocks[g][3]/prior['models'][arm][g]['rna_fold'][-1])) for g in PANEL)
    if discrepancy!=0:
        raise ValueError(f'20-gene exact replay failed for {arm}: {discrepancy}')
    return dict(arm=arm,sbml_sha256=sha256(model.encode()).hexdigest(),matched_20_max_log2_difference=discrepancy,
                all_state_scaled_error=errors,genes=stocks)


def map_count_rows(records,identifiers):
    symbols={g:[] for g in identifiers}
    ensembl={i:[] for i in identifiers.values()}
    for row in records:
        symbol,identifier=row[1],re.sub(r'\.[0-9]+(?=_PAR_Y$|$)', '', row[0])
        if symbol in symbols:
            symbols[symbol].append(row)
        if identifier in ensembl:
            ensembl[identifier].append(row)
    matched={}
    for gene,identifier in identifiers.items():
        name_hits,id_hits=symbols[gene],ensembl[identifier]
        if not name_hits and not id_hits:
            matched[gene]=None,'model_gene_absent_from_counts'
        elif len(name_hits)>1:
            matched[gene]=None,'ambiguous_gene_symbol'
        elif len(id_hits)>1:
            matched[gene]=None,'ambiguous_ensembl_id'
        elif not name_hits or not id_hits or name_hits[0] is not id_hits[0]:
            matched[gene]=None,'count_identifier_symbol_disagreement'
        else:
            matched[gene]=name_hits[0],None
    return matched


def group_summary(rows, genes):
    if not genes:
        return dict(genes=[],n=0)
    constant=mean(abs(rows[g]['observed_log2']) for g in genes)
    methods={}
    for arm in rows[genes[0]]['predicted_log2']:
        modeled=[rows[g]['predicted_log2'][arm] for g in genes]
        observed=[rows[g]['observed_log2'] for g in genes]
        skills=[abs(y)-abs(y-p) for y,p in zip(observed,modeled)]
        methods[arm]=dict(mae=mean(abs(y-p) for y,p in zip(observed,modeled)),skill_vs_constant=mean(skills),
            nonflat_genes=sum(abs(p)>1e-5 for p in modeled),abs_log2_above_0p1_genes=sum(abs(p)>.1 for p in modeled),
            better_than_constant_by_1e_minus_5=sum(s>1e-5 for s in skills),
            worse_than_constant_by_1e_minus_5=sum(s< -1e-5 for s in skills))
    return dict(genes=genes,n=len(genes),no_change_mae=constant,models=methods)


def score(digest):
    from urllib.request import urlopen
    if sha256(FORECAST.read_bytes()).hexdigest()!=digest:
        raise ValueError('Unregistered forecast checksum')
    forecast=read(FORECAST)
    ids=source_identifiers()
    if forecast['ids']!=ids or set(forecast['models'])!=set(ARMS):
        raise ValueError('Sealed assay schema changed')
    prior=read(RESULTS/'gse282654_dusp6_score.json')
    with urlopen(COUNTS_URL,timeout=60) as response:
        compressed=response.read(MAX_COMPRESSED+1)
    plain=unpack_counts(compressed)
    if (sha256(compressed).hexdigest()!=prior['input_compressed_sha256']
            or sha256(plain).hexdigest()!=prior['input_uncompressed_sha256']):
        raise ValueError('Count release mismatch')
    replay=score_csv(plain,0.)
    if replay['size_factors']!=prior['size_factors'] or replay['normalized_DUSP6_samples']!=prior['normalized_DUSP6_samples']:
        raise ValueError('Historical normalization replay failed')
    samples=[HEADER.index(c) for c in SELECTED_COLUMNS]
    factors=[prior['size_factors'][c] for c in SELECTED_COLUMNS]
    records=csv.reader(io.StringIO(plain.decode()))
    if next(records)!=HEADER:
        raise ValueError('Unexpected column order')
    matches=map_count_rows(records,ids)
    rows={}
    for gene,(row,reason) in matches.items():
        r={'id':ids[gene],'reasons':[]}
        # The archived annotation audit distinguishes the legitimate owners
        # from the incorrect CDK6 ID and the unsupported EGFR variant.
        if gene in ('CDK6','EGFRvIII'):
            r['reasons'].append('quarantined_CDK6_source_id' if gene=='CDK6' else 'EGFR_variant_not_gene_resolved')
        if reason:
            r['reasons'].append(reason)
        else:
            counts=[float(row[i]) for i in samples]
            values=[n/f for n,f in zip(counts,factors)]
            control,treated=mean(values[:3]),mean(values[3:])
            r.update(counts=counts,normalized_means=dict(PBS=control,EGF=treated))
            if min(control,treated)<=0:
                r['reasons'].append('nonpositive_observed_group_mean')
            else:
                r['observed_log2']=math.log2(treated/control)
        estimates={a:forecast['models'][a]['genes'][gene] for a in ARMS}
        undefined={a:values[-1] for a,values in estimates.items() if values[-1] is not None}
        if undefined:
            r['reasons'].append('undefined_model_fold')
            r['model_exclusions']=undefined
        if not r['reasons']:
            r['predicted_log2']={a:math.log2(v[3]) for a,v in estimates.items()}
            r['skill_vs_constant']={a:abs(r['observed_log2'])-abs(v-r['observed_log2']) for a,v in r['predicted_log2'].items()}
        rows[gene]=r
    eligible={g for g,r in rows.items() if not r['reasons']}
    regulated={r['gene'] for r in read(RESULTS/'signal_dependent_expression_candidates_v2.json')['inventory']}
    known=set(PANEL)|{'DUSP6','MYC'}
    groups={'all':eligible,'previous_20':eligible&set(PANEL),'known_DUSP6_MYC':eligible&{'DUSP6','MYC'},
            'remaining_gene_outcomes':eligible-known,'source_regulated':eligible&regulated,'other_native':eligible-regulated,
            'remaining_regulated':(eligible&regulated)-known}
    return dict(series='GSE282654',assay='24-hour 1.56 nM EGF / matched PBS',forecast_sha256=digest,
                compressed_counts_sha256=sha256(compressed).hexdigest(),sample_order=SELECTED_COLUMNS,
                size_factors=factors,normalization_genes=replay['normalization_genes'],genes=rows,
                summary={name:group_summary(rows,sorted(gs)) for name,gs in groups.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=[*ARMS,'freeze','score'])
    p.add_argument('--work',type=Path,default=Path('/tmp/vhcell-native-rna-141'))
    p.add_argument('--digest')
    args=p.parse_args()
    if args.operation in ARMS:
        args.work.mkdir(exist_ok=True)
        write(args.work/(args.operation+'.json.gz'),arm_forecast(args.operation))
    elif args.operation=='freeze':
        ids=source_identifiers()
        arms={name:read(args.work/(name+'.json.gz')) for name in ARMS}
        if any(r['arm']!=name or set(r['genes'])!=set(ids) for name,r in arms.items()):
            raise ValueError('Missing native RNA forecast')
        write(FORECAST,dict(series='GSE282654',ids=ids,species_sha256=SPECIES_SHA,
                            columns=['prepared_nM','PBS_24h_nM','EGF_24h_nM','EGF/PBS_fold','undefined_reason'],models=arms))
    else:
        write(SCORE,score(args.digest))


if __name__=='__main__':
    main()
