"""Validate transfer of a delayed cell-cycle RNA response to three lipid perturbations."""
import argparse
import csv
import gzip
from math import log2
from pathlib import Path
import re
from statistics import mean
import xml.etree.ElementTree as ET

from map_rna_columns_metadata import filename_metadata_link
from score_benary_single_cell import score_panel
from score_broad_rna_transfer import COUNT_SOURCE
from score_dusp6_gse282654 import median_ratio_factors
from score_flat90_transfer import RESULTS,read_json,require,save,sha

SEAL=RESULTS/'lipid_checkpoint_forecast_seal.json'
SEAL_SHA='bc01035d80830dedfaab94a7458ae3db7d747f201af0f8a6e47d69987ef71395'


def paired(counts,factors,indices,drug,h):
    replicates=[];eligible=True
    for rep in (1,2,3):
        i,j=indices[(drug,h,rep)],indices[('DMSO',h,rep)]
        eligible=eligible and min(counts[i],counts[j])>=10
        ratio=log2(counts[i]*factors[j]/(counts[j]*factors[i])) if min(counts[i],counts[j])>0 else None
        replicates.append(ratio)
    return dict(eligible=eligible,mean=mean(replicates) if None not in replicates else None,replicates=replicates)


def physical_columns(directory,header):
    records={};current=None
    with gzip.open(directory/'family.soft.gz','rt') as source:
        for line in source:
            key,sep,v=line.rstrip().partition(' = ')
            if not sep:
                continue
            if key=='^SAMPLE':
                records[v]={};current=records[v]
            if current is None:
                continue
            if key=='!Sample_title':
                current['title']=v
            elif key=='!Sample_relation':
                if v.startswith('SRA:'):
                    current['SRA_experiment']=re.search(r'SRX\d+',v)[0]
                elif v.startswith('BioSample:'):
                    current['BioSample']=re.search(r'SAMN\d+',v)[0]
            elif key=='!Sample_characteristics_ch1':
                k,_,val=v.partition(': ');current[k]=val
    pairs={};links={}
    for package in ET.parse(directory/'sra_packages.xml').getroot().findall('EXPERIMENT_PACKAGE'):
        gsm=package.find('SAMPLE').get('alias')
        r=records[gsm]
        require(r['genotype']=='WT' and r['cell line']=='MCF-10A','Wrong recipient line')
        run=package.find('RUN_SET/RUN').get('accession');expected=dict(r,GEO=gsm,SRA_run=run)
        doc=ET.Element('EXPERIMENT_PACKAGE_SET');doc.append(package)
        link=filename_metadata_link(ET.tostring(doc),expected,header[1:])
        links[gsm]=dict(**link,title=r['title'],treatment=r['treatment'])
        match=re.fullmatch(r'MCF-10A cells, EGF, (C75|SCDi|GSKi|DMSO), (3|6)h, biol rep ([123])',r['title'])
        if match:
            drug,h,rep=match.groups()
            require(r['treatment']==f'EGF 9h plus {drug} {h}h','Unexpected drug, time or treatment')
            key=drug,int(h),int(rep);require(key not in pairs,'Duplicate condition');pairs[key]=header.index(link['processed_column_identifier'])-1
    require(len(links)==len(records)==30 and {v['processed_column_identifier'] for v in links.values()}==set(header[1:])
            and len(pairs)==24,'Incomplete physical columns or treatment pairs')
    return links,pairs


def panels(observed,curves,panel):
    # All three cultures define primary support even when comparing a two-culture sensitivity.
    eligible=[g for g in panel if g in observed and all(v['eligible'] for v in observed[g])]
    summaries={}
    for r in ('mean',0,1,2):
        by_gene={g:[v['mean'] if r=='mean' else v['replicates'][r] for v in observed[g]] for g in eligible}
        scores={}
        for model,expected in curves.items():
            errors={g:mean(abs(a-b) for a,b in zip(expected[g],v,strict=True)) for g,v in by_gene.items()}
            scores[model]=dict(mae=mean(errors.values()) if errors else None,n=len(errors),
                               wins=sum(mean(map(abs,by_gene[g]))-v>1e-6 for g,v in errors.items()),gene_mae=errors)
        summaries['mean' if r=='mean' else f'rep{r+1}']=scores
    paired_cultures={}
    for i,j in ((0,1),(1,2),(0,2)):
        subset={g:[dict(eligible=v['eligible'],replicates=[v['replicates'][i],v['replicates'][j]],
                        mean=mean([v['replicates'][i],v['replicates'][j]]) if v['eligible'] else None) for v in obs]
                for g,obs in observed.items()}
        scored=score_panel(subset,curves,panel)['mean']
        paired_cultures[f'{i+1},{j+1}']={k:v['mae'] for k,v in scored.items()}
    summaries['two_culture_mae']=paired_cultures
    return summaries


def study(directory,matrix):
    require(sha(SEAL)==SEAL_SHA and sha(matrix)==COUNT_SOURCE[2],'Forecast or deposited matrix changed')
    symbols=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    known=read_json(RESULTS/'ccne2_medium_release_external_score.json.gz')['target_identities']
    names={v[1]:g for g,v in known.items()}
    names['MYC']='MYC'
    rows=[];targets={};labels=set()
    with gzip.open(matrix,'rt') as file:
        reader=csv.reader(file,delimiter='\t');header=next(reader);links,indices=physical_columns(directory,header)
        for row in reader:
            require(len(row)==len(header) and row[0] not in labels and all(x.isdecimal() for x in row[1:]),'Malformed count matrix')
            labels.add(row[0]);counts=list(map(int,row[1:]));rows.append(counts)
            if row[0] in names:
                targets[names[row[0]]]=counts
    factors=median_ratio_factors(rows);totals=list(map(sum,zip(*rows)))
    norms={'median_ratio':factors,'library_total':totals}
    model_files=read_json(SEAL)['models'];models={'constant':{g:[0.,0.] for g in targets}}
    for strength,registered in model_files.items():
        p=RESULTS/f'lipid_checkpoint_{strength}_tight.json.gz'
        require(sha(p)==registered['files'][p.name],'Changed live model')
        s=read_json(p)
        for u in ('0.5','1.0'):
            models[strength+'_'+u]={g:s['log2_vs_vehicle'][u][g][1:] for g in targets}
    measures={};reports={}
    groups={'all':symbols['target_ids'],'persistent':symbols['repeat_misses'],'MYC':['MYC']}
    for method,f in norms.items():
        measures[method]={d:{g:[paired(v,f,indices,d,h) for h in (3,6)] for g,v in targets.items()}
                          for d in ('C75','GSKi','SCDi')}
        reports[method]={d:{p:panels(obs,models,r) for p,r in groups.items()} for d,obs in measures[method].items()}
        joined={g:measures[method]['C75'][g]+measures[method]['GSKi'][g] for g in targets}
        two_drugs={name:{g:v+v for g,v in m.items()} for name,m in models.items()}
        reports[method]['paired_FASN']={p:panels(joined,two_drugs,r) for p,r in groups.items()}
    agreement={}
    for h,i in [(3,0),(6,1)]:
        a,b=[measures['median_ratio'][d] for d in ('C75','GSKi')]
        pairs=[(a[g][i]['mean'],b[g][i]['mean']) for g in symbols['target_ids'] if g in targets and a[g][i]['eligible'] and b[g][i]['eligible']]
        agreement[h]=dict(n=len(pairs),same_sign=sum(v*w>0 for v,w in pairs),mae_between_compounds=mean(abs(v-w) for v,w in pairs))
    return dict(seal_sha256=SEAL_SHA,source_sha256={p.name:sha(p) for p in (matrix,directory/'family.soft.gz',directory/'sra_packages.xml')},
                gene_count=len(rows),n_positive=sum(min(r)>0 for r in rows),symbol_to_column_label={g:n for n,g in names.items() if g in targets},
                links=links,normalization=norms,shared_FASN_observation=agreement,observations=measures,score=reports,scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('directory',type=Path);cli.add_argument('matrix',type=Path)
    args=cli.parse_args();save(RESULTS/'lipid_checkpoint_external_score.json.gz',study(args.directory,args.matrix))
