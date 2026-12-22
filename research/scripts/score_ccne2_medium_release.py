"""Validate frozen growth-medium and CDK4/6 responses against independent MCF10A read counts."""
import argparse
from collections import defaultdict
import csv
import gzip
from math import log2
from pathlib import Path
import re
from statistics import mean

from score_dusp6_gse282654 import median_ratio_factors
from score_flat90_transfer import RESULTS,read_json,require,save,sha

REG=RESULTS/'flat90_gupta_stock_freeze.json'
SEAL=RESULTS/'ccne2_medium_release_seal.json'


def contrasts(counts,factors,groups):
    records={'release':{},'inhibition':{}}
    for (arm,h),indices in groups.items():
        if h==0:
            continue
        name='inhibition' if arm=='Palbociclib' else 'release'
        control=groups[('DMSO',h) if name=='inhibition' else ('None',0)]
        norm=lambda i:counts[i]/factors[i]
        treated={rep:norm(i) for rep,i in indices}
        ref={rep:norm(i) for rep,i in control}
        both=treated.keys()&ref.keys()
        records[name][h]=dict(eligible=all(counts[i]>=10 for _,i in [*indices,*control]),
                              pooled=log2(mean(treated.values())/mean(ref.values())) if min(mean(treated.values()),mean(ref.values()))>0 else None,
                              replicates={r:log2(treated[r]/ref[r]) for r in both if min(treated[r],ref[r])>0})
    return records


def groups_for(samples,headers):
    groups=defaultdict(list)
    used=set()
    for sample in samples:
        attrs=dict(s.split(': ',1) for s in sample['attributes'])
        require(attrs['cell type']=='MCF10A','Incorrect cell type')
        h=int(attrs['time since release (hours)']);arm=attrs['drug treatment']
        match=re.fullmatch(r'MCF10A replicate([1-3])-(\d+)h(?: (DMSO|CDK4/6i))?',sample['title'])
        require(match and int(match[2])==h and {None:'None','CDK4/6i':'Palbociclib','DMSO':'DMSO'}[match[3]]==arm,
                'GEO labels inconsistent')
        rep=int(match[1])
        hits=[i for i,s in enumerate(headers) if s==sample['id'] or 'MCF10A '+s==sample['title']]
        require(len(hits)==1 and hits[0] not in used,'Ambiguous count column for '+sample['id'])
        used.add(hits[0]);groups[arm,h].append((rep,hits[0]))
    require(len(samples)==len(used)==len(headers)==31,'Incorrect physical sample set')
    for (arm,h),ids in groups.items():
        require(len(set(r for r,i in ids))==len(ids)==(2 if h==24 else 3),'Incomplete replicate block')
    return groups


def evaluate(curves,observed,genes,arm,reference):
    hours=sorted(next(iter(observed.values()))[arm])
    panels={'pooled':None,**{str(i):i for i in (1,2,3)}}
    report={}
    for label,replicate in panels.items():
        available={}
        for g in genes:
            if g not in observed:
                continue
            readings=observed[g][arm]
            selected={h:(v['pooled'] if replicate is None else v['replicates'].get(replicate)) for h,v in readings.items() if v['eligible']}
            # For a pooled or replicate score the whole enrolled set of clocks must have ten reads in every relevant sample.
            # Replicate numbers missing by design at 24 h use the other enrolled clocks for that label.
            expected=[h for h in hours if replicate is None or replicate in reference[arm,h]]
            if expected and all(selected.get(h) is not None for h in expected):
                available[g]={h:selected[h] for h in expected}
        scores={}
        for name,prediction in curves.items():
            per_gene={g:mean(abs((prediction[g,h] if prediction is not None else 0.)-v) for h,v in vals.items())
                      for g,vals in available.items()}
            constant={g:mean(abs(v) for v in available[g].values()) for g in available}
            scores[name]=dict(n=len(per_gene),mae=mean(per_gene.values()) if per_gene else None,
                              wins=sum(v<constant[g] for g,v in per_gene.items()),
                              by_hour={h:mean(abs((prediction[g,h] if prediction is not None else 0.)-v[h])
                                       for g,v in available.items() if h in v) for h in hours if any(h in v for v in available.values())})
        report[label]=scores
    return report


def study(directory,expected_seal):
    require(sha(SEAL)==expected_seal,'Medium forecast seal changed')
    seal=read_json(SEAL)
    registration=read_json(REG)
    genes=registration['target_ids']
    matrix=directory/'GSE173509_GEO_raw_counts.txt.gz'
    samples=read_json(directory/'samples.json')
    annotation=directory/'gencode.v25.annotation.gtf.gz'
    label_ids=defaultdict(set)
    with gzip.open(annotation,'rt') as stream:
        for line in stream:
            if line.startswith('#'):
                continue
            fields=line.rstrip('\n').split('\t')
            if fields[2]=='gene':
                symbol=re.search(r'gene_name "([^"]+)"',fields[8])
                stable=re.search(r'gene_id "(ENSG\d+)\.\d+"',fields[8])
                if symbol and stable:
                    label_ids[symbol[1]].add(stable[1])
    historical=read_json(RESULTS/'flat90_external_registration.json.gz')['genes']
    symbols={g:[n for n in historical[g]['accepted_symbols'] if label_ids.get(n)=={identifier}]
             for g,identifier in genes.items()}
    names={n:g for g,aliases in symbols.items() for n in aliases}
    require(len(names)==sum(len(a) for a in symbols.values()),'Panel aliases overlap')
    count_rows=[]
    targets={}
    with gzip.open(matrix,'rt') as stream:
        reader=csv.reader(stream,delimiter='\t')
        header=next(reader)
        require(header[:2]==['Geneid','Length (bp)'],'Unexpected deposited matrix feature columns')
        groups=groups_for(samples,header[2:])
        for fields in reader:
            require(len(fields)==len(header) and int(fields[1])>0,'Invalid gene or count width')
            counts=[int(v) for v in fields[2:]]
            require(min(counts)>=0,'Negative source count')
            count_rows.append(counts)
            if fields[0] in names:
                g=names[fields[0]]
                require(g not in targets,'Multiple count rows for '+g)
                targets[g]=dict(symbol=fields[0],counts=counts,bases=int(fields[1]))
    factors=median_ratio_factors(count_rows)
    positive=sum(min(row)>0 for row in count_rows)
    totals=[sum(col) for col in zip(*count_rows)]
    norms={'median_ratio':factors,'library_total':[n/mean(totals) for n in totals]}
    observed={method:{g:contrasts(row['counts'],scale,groups) for g,row in targets.items()} for method,scale in norms.items()}
    references={('inhibition' if arm=='Palbociclib' else 'release',h):{rep for rep,_ in indices}
                for (arm,h),indices in groups.items() if h>0}
    studies={}
    for variant,v in seal['models'].items():
        name='ccne2_medium_release_'+variant+'_tight.json.gz'
        path=RESULTS/name
        require(sha(path)==v['files'][name],'Sealed prediction differs')
        studies[variant]=read_json(path)
    summaries={}
    forecast_ccne2={}
    for prep in ('48','60','72'):
        for arm,residual in [('release','1.0'),('inhibition','0.1'),('inhibition','0.0')]:
            key=f'{prep}h_{arm}_{residual}'
            arms={'constant':None}
            for variant,study in studies.items():
                stocks=study['concentration_nM'][prep]
                estimates={}
                for g in genes:
                    for i,h in enumerate(study['hours']):
                        denom=stocks['1.0'][g][i if arm=='inhibition' else 0]
                        estimates[g,h]=log2(stocks[residual][g][i]/denom)
                arms[variant]=estimates
                forecast_ccne2.setdefault(key,{})[variant]={h:estimates['CCNE2',h] for h in study['hours']}
            summaries[key]={method:{group:evaluate(arms,outcomes,roster,arm,references)
                            for group,roster in [('all',genes),('persistent',registration['repeat_misses']),('CCNE2',['CCNE2'])]}
                            for method,outcomes in observed.items()}
    return dict(seal_sha256=expected_seal,matrix_sha256=sha(matrix),samples_sha256=sha(directory/'samples.json'),
                row_count=len(count_rows),annotation_sha256=sha(annotation),normalization_genes=positive,
                sample_columns=header[2:],target_identities={g:[genes[g],v['symbol']] for g,v in targets.items()},factors=norms,
                observed=observed,summaries=summaries,ccne2_modeled_log2=forecast_ccne2,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path);cli.add_argument('--forecast-sha256',required=True)
    args=cli.parse_args()
    save(RESULTS/'ccne2_medium_release_external_score.json.gz',study(args.directory,args.forecast_sha256))
