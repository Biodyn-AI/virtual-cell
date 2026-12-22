"""Transfer the frozen PIP3 calibration to published RNA levels and independently normalized counts."""
import argparse
import csv
import gzip
from math import isfinite, log2
from pathlib import Path
import re
from statistics import mean

from score_dusp6_gse282654 import median_ratio_factors
from score_dusp6_gse69822 import COLUMNS, MINUTES
from score_flat90_transfer import RESULTS, read_json, require, save, sha

FIT=RESULTS/'class_i_pi3k_a66_lipid_fit.json.gz'
REGISTER=RESULTS/'flat90_gupta_stock_freeze.json'
SEAL=RESULTS/'class_i_a66_blinded_forecast.json'
AUTHOR_SHA='fbdded3e562a6a8539d9e98b4b974260b8a288ae40dc1e388ac9d7c3d00a7b18'
EXTRAS={'MYC':'ENSG00000136997','DUSP6':'ENSG00000139318'}


def contrasts(vehicle,drug,drug_only):
    require(len(vehicle)==len(drug)>1 and all(isfinite(x) and x>0 for x in [*vehicle,*drug,drug_only]),
            'Nonpositive RNA abundance or wrong clock count')
    direct=[log2(a/b) for a,b in zip(drug,vehicle)]
    return dict(own_baseline=[x-direct[0] for x in direct[1:]],direct=direct[1:],
                late_vs_inhibitor_only=log2(drug[-1]/drug_only))


def summarize(observed,prediction):
    require(set(observed)==set(prediction) and bool(observed),'Unmatched RNA panel')
    by_gene={}
    for gene,truth in observed.items():
        curve=prediction[gene]
        require(len(curve)==len(truth)>0,'Mismatched times')
        mae=mean(abs(a-b) for a,b in zip(curve,truth))
        baseline=mean(map(abs,truth))
        by_gene[gene]=dict(model=mae,constant=baseline,gain=baseline-mae)
    return dict(genes=by_gene,model_mae=mean(r['model'] for r in by_gene.values()),
                constant_mae=mean(r['constant'] for r in by_gene.values()),
                wins=sorted(g for g,r in by_gene.items() if r['gain']>1e-6),
                gains_above_0_01=sorted(g for g,r in by_gene.items() if r['gain']>.01))


def published_means(file,ids):
    by_id={v:g for g,v in ids.items()}; records={g:{} for g in ids}
    with gzip.open(file,'rt') as stream:
        require(next(stream).strip()=='id hgnc_symbol Condition time RPKM SD','Unexpected RPKM table')
        for line in stream:
            ident,symbol,rest=line.rstrip().split(' ',2)
            if ident not in by_id:
                continue
            condition,minute,rpkm,sd=rest.rsplit(' ',3)
            if condition in ('WT','A66','A66 no EGF'):
                key=(condition,int(minute)); row=records[by_id[ident]]
                require(key not in row and float(rpkm)>=0 and float(sd)>=0,'Duplicate or invalid RPKM group')
                row[key]=(float(rpkm),float(sd),symbol)
    output={}
    for g,entries in records.items():
        required=[(arm,t) for arm in ('WT','A66') for t in MINUTES]
        if any(k not in entries for k in [*required,('A66 no EGF',300)]):
            continue
        groups={arm:[entries[arm,t][0] for t in MINUTES] for arm in ('WT','A66')}
        alone=entries['A66 no EGF',300][0]
        if min(*groups['WT'],*groups['A66'])>=1 and alone>0:
            output[g]=dict(**contrasts(groups['WT'],groups['A66'],alone),groups=groups,A66_only=alone,
                           group_SD={arm:[entries[arm,t][1] for t in MINUTES] for arm in ('WT','A66')})
    return output


def original_counts(file,ids,author):
    require(sha(author)==AUTHOR_SHA and 'd[cond == "ko", `:=`(cond, "A66")]' in author.read_text()
            and 'd[cond == "konost", `:=`(cond, "A66 no EGF")]' in author.read_text(),'Original drug column aliases changed')
    cols=COLUMNS+[f'ko_{rep}_{t}' for t in MINUTES for rep in (2,3,4)]+[f'konost_{rep}_300' for rep in (1,2,3)]
    rows=[];by_id={v:g for g,v in ids.items()};targets={};seen=set()
    with gzip.open(file,'rt') as stream:
        reader=csv.DictReader(stream)
        require(len(cols)==len(set(cols))==39 and set(cols)<=set(reader.fieldnames),'Mismatched physical libraries')
        for row in reader:
            key=row['Gene_ID'].split('.')[0]
            if not re.fullmatch('ENSG[0-9]{11}', key):
                continue
            require(key not in seen,'Duplicated source gene');seen.add(key)
            values=[int(row[c]) for c in cols];rows.append(values)
            if key in by_id:
                targets[by_id[key]]=values
    sf=median_ratio_factors(rows);output={}
    for gene,counts in targets.items():
        if min(counts[:36])<10 or sum(counts[36:])==0:
            continue
        vals=[n/f for n,f in zip(counts,sf)]
        groups=[mean(vals[j:j+3]) for j in range(0,39,3)]
        output[gene]=dict(**contrasts(groups[:6],groups[6:12],groups[12]),counts=counts,group_means=groups)
    return output,dict(columns=cols,size_factors=sf,factor_genes=sum(min(row)>0 for row in rows),all_genes=len(rows))


def projection(base,drug,times,g):
    indices=[times.index(t) for t in MINUTES]
    def selected(arm,condition):
        return [arm[condition][g][i] for i in indices]
    return contrasts(selected(base,'EGF'),selected(drug,'EGF'),drug['mock'][g][indices[-1]])


def run(folder,author):
    donors=read_json(FIT);lock=read_json(SEAL);registry=read_json(REGISTER)
    require(all(sha(RESULTS/n)==h for n,h in lock['forecasts'].items()),'Frozen original cell changed')
    fixed=read_json(RESULTS/'class_i_pi3k_a66_tight.json.gz');times=fixed['minutes'];fraction=str(donors['fraction'])
    paths=[RESULTS/('class_i_a66_lipid_transfer_'+grade+'.json.gz') for grade in ('tight','standard')]
    fitted,coarse=[read_json(p) for p in paths]
    require(all(set(r['residuals'])=={fraction} and r['sbml_sha256']==fixed['sbml_sha256']
                and r['minutes']==times for r in (fitted,coarse)),'Changed fitted substrate forecast')
    targets={**registry['target_ids'],**EXTRAS};base=fixed['residuals']['1.0']
    scenarios={'lipid_fit':fitted['residuals'][fraction],'fixed_tenth':fixed['residuals']['0.1'],
               'fixed_half':fixed['residuals']['0.5']}
    forecasts={s:{g:projection(base,arm,times,g) for g in targets} for s,arm in scenarios.items()}
    drift=max(abs(v-w) for g in targets for v,w in zip(forecasts['lipid_fit'][g]['own_baseline'],
              projection(base,coarse['residuals'][fraction],times,g)['own_baseline']))
    require(drift<1e-5,'Fitted primary RNA contrasts change with integration tolerance')
    rpkm=folder/'GSE69822_RNA-Seq_RPKMs.txt.gz';counts=folder/'GSE69822_RNA-Seq_Raw_Counts.txt.gz'
    previous=read_json(RESULTS/'flat90_gse69822_score.json.gz')['source']['source_sha256']
    require(sha(rpkm)==previous['rpkm'] and sha(counts)==previous['counts'],'Original RNA sources changed')
    originals=read_json(RESULTS/'foxo3_a66_run_clocks.json.gz')
    require(originals['project']=='SRP059431' and len(originals['confirmed'])==21,'Missing original inhibitor clocks')
    raw,normalization=original_counts(counts,targets,author)
    observations={'published_RPKM':published_means(rpkm,targets),'median_ratio_counts':raw}
    panels={}
    for source,records in observations.items():
        enrolled=sorted(set(records)&set(registry['target_ids']))
        panels[source]={}
        for contrast in ('own_baseline','direct','late_vs_inhibitor_only'):
            def project(record):
                val=record[contrast]
                return val if isinstance(val,list) else [val]
            truth={g:project(records[g]) for g in enrolled}
            panels[source][contrast]={s:summarize(truth,{g:project(pred[g]) for g in enrolled}) for s,pred in forecasts.items()}
    return dict(fraction=donors['fraction'],minutes=MINUTES,source_sha256={p.name:sha(p) for p in
        [FIT,SEAL,REGISTER,*paths,counts,rpkm,author,Path(__file__),RESULTS/'foxo3_a66_run_clocks.json.gz']},
        numerical_drift_log2=drift,normalization=normalization,observations=observations,forecasts=forecasts,panels=panels,
        previous_target='FOXO3',secondary_RNAs=list(EXTRAS),persistent_targets=registry['repeat_misses'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('folder',type=Path);cli.add_argument('author',type=Path)
    args=cli.parse_args();save(RESULTS/'class_i_a66_rna_transfer.json.gz',run(args.folder,args.author))
