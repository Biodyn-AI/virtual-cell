"""Calibrate human-cell exonic RNA cohort loss and challenge the result at a withheld six-hour harvest."""
import argparse
from math import exp,isfinite,log,log2,sqrt
from pathlib import Path
from statistics import mean

from score_flat90_transfer import REG,RESULTS,ROOT,read_json,require,save,sha

PLAN=ROOT/'docs/HUMAN_RNA_COHORT_DECAY_PROTOCOL.md'
FIT=RESULTS/'human_rna_chase_turnover_fit.json.gz'
HALVES=RESULTS/'flat90_turnover_bound_diagnostic.json.gz'
STANDARDS=['nMap_IVT_AGP23','nMap_IVT_OBF5']
EXTRA={'MYC':('ENSG00000136997',48.),'FZR1':('ENSG00000105325',8.52*60),'CDH1':('ENSG00000039068',None)}


def spike_ratio(counts,samples,standard):
    require(len(counts)==len(samples)==4 and all(isfinite(n) and n>=0 for n in counts)
            and min(counts[:2])>0,'Invalid calibration cohort counts')
    signals=[c*s['spike_ng_each']/s[standard] for c,s in zip(counts,samples)]
    return mean(signals[2:])/mean(signals[:2]),[signals[i+2]/signals[i] for i in (0,1)]


def calibrate_gene(counts,samples,native_half):
    default=dict(rate_multiplier={'shrunk':1.,'full':1.},eligible_for_edit=False)
    if len(counts)!=4 or any(x is None or x<10 for x in counts):
        return dict(**default,reason='fewer than ten reads or unresolved identity')
    ratios={s:spike_ratio(counts,samples,s) for s in STANDARDS}
    pooled=sqrt(ratios[STANDARDS[0]][0]*ratios[STANDARDS[1]][0])
    evidence=dict(pooled_fraction_2h=pooled,spike_fractions=ratios,
                  empirical_half_min=(-120*log(2)/log(pooled)) if 0<pooled<1 else None)
    if native_half is None:
        return dict(**default,**evidence,reason='no inherited half-life for this identity')
    individual=[q for s in STANDARDS for q in ratios[s][1]]
    if not all(0<q<1 for q in individual):
        return dict(**default,**evidence,reason='at least one labeled fraction did not decline')
    rates=[-log(q)/120 for q in individual]
    if max(rates)>3*min(rates):
        return dict(**default,**evidence,reason='replicate or standard rates span more than threefold')
    raw_rate=native_half/evidence['empirical_half_min']
    return dict(**evidence,eligible_for_edit=True,raw_rate_multiplier=raw_rate,
                rate_multiplier={'shrunk':min(4.,max(.25,sqrt(raw_rate))),'full':min(4.,max(.25,raw_rate))})


def identities():
    registered=read_json(REG)['genes']
    spec=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    targets=spec['target_ids']
    names={registered[g]['id']:(g,set(registered[g]['accepted_symbols'])) for g in targets}
    names.update({identifier:(g,{g}) for g,(identifier,_) in EXTRA.items()})
    require(len(names)==92,'Panel stable identities collide')
    return names,targets,spec['repeat_misses']


def extract(folder,phase,names):
    samples=read_json(folder/(phase+'-sources.json'))
    expected=read_json(RESULTS/'dusp6_rna_chase_spikes.json')['samples']
    enrolled=[s for s in expected if (s['hour']==6)==(phase=='held')]
    require([(s['feature'],s['hour'],s['rep']) for s in samples]==[(s['feature'],s['hour'],s['rep']) for s in enrolled],
            'Sample enrollment or order changed')
    by_gene={g:[] for g,_ in names.values()}
    for sample,enrolled_sample in zip(samples,enrolled):
        require(all(sample[k]==enrolled_sample[k] and sample[k]>0 for k in [*STANDARDS,'spike_ng_each']),
                'External spike metadata changed')
        f=folder/(sample['feature']+'.tsv')
        require(sha(f)==sample['sha256'],'ENCODE table identity mismatch')
        records={}
        with f.open() as stream:
            for line in stream:
                row=line.rstrip('\n').split('\t')
                require(len(row)==13,'Unexpected genic feature table')
                if row[7]!='exon_sense':
                    continue
                accession,separator,symbol=row[3].partition('/')
                stable=accession.split('.')[0]
                if stable not in names:
                    continue
                gene,allowed=names[stable]
                if not separator or symbol not in allowed:
                    continue
                require(gene not in records,'Duplicate matched sense-exon record for '+gene)
                count=float(row[10])
                require(isfinite(count) and count>=0,'Invalid labeled read count')
                records[gene]=dict(count=count,bases=int(row[9]),row_id=row[3])
        for g,rows in by_gene.items():
            rows.append(records.get(g))
    for g,rows in by_gene.items():
        require(len({r['bases'] for r in rows if r is not None})<=1,'Exonic length changed for '+g)
    return samples,by_gene


def fit(folder):
    ids,targets,hard=identities()
    samples,rows=extract(folder,'train',ids)
    half=read_json(HALVES)['half_life_minutes']
    half={**{g:half[g] for g in targets},**{g:v[1] for g,v in EXTRA.items()}}
    records={}
    for g,m in rows.items():
        counts=[r['count'] if r else None for r in m]
        c=calibrate_gene(counts,samples,half[g])
        predictions={arm:exp(-360*log(2)*factor/half[g]) for arm,factor in
                     {'native':1.,**c['rate_multiplier']}.items()} if half[g] else {}
        records[g]=dict(calibration=c,half_native_min=half[g],prediction_6h=predictions,source_rows=m)
    return dict(targets=targets,persistent=hard,extra=list(EXTRA),genes=records,training_samples=samples,
                plan_sha256=sha(PLAN),script_sha256=sha(Path(__file__)),native_sha256=sha(HALVES))


def score(folder,digest):
    require(sha(FIT)==digest,'Six-hour cohort forecast changed')
    fitted=read_json(FIT)
    require(fitted['plan_sha256']==sha(PLAN) and fitted['script_sha256']==sha(Path(__file__)),'Cohort forecast protocol changed')
    ids,targets,hard=identities()
    samples,hold=extract(folder,'held',ids)
    outcomes={}
    for g,r in fitted['genes'].items():
        reduced=r['source_rows'][:2]+hold[g]
        counts=[x['count'] if x else None for x in reduced]
        if not all(x is not None and x>0 for x in counts):
            outcomes[g]=dict(eligible=False,counts=counts);continue
        require(len({x['bases'] for x in reduced})==1,'Six-hour gene observation changed effective length')
        meta=fitted['training_samples'][:2]+samples
        measured={s:spike_ratio(counts,meta,s)[0] for s in STANDARDS}
        measured['pooled']=sqrt(measured[STANDARDS[0]]*measured[STANDARDS[1]])
        outcomes[g]=dict(eligible=min(counts)>=10 and all(x is not None and x['count']>=10 for x in r['source_rows']),
                         counts=counts,fractions=measured,errors_log2={s:{a:abs(log2(p)-log2(y)) for a,p in r['prediction_6h'].items()}
                                                                  for s,y in measured.items()})
    groups={'all':list(targets),'persistent':hard,'edited':[g for g in targets if fitted['genes'][g]['calibration']['eligible_for_edit']]}
    summaries={}
    for threshold in ['primary','positive']:
        for group,roster in groups.items():
            valid=[outcomes[g] for g in roster if 'errors_log2' in outcomes[g] and (threshold=='positive' or outcomes[g]['eligible'])]
            for reference in [*STANDARDS,'pooled']:
                summaries.setdefault(threshold,{}).setdefault(group,{})[reference]={a:dict(n=len(valid),
                    mae=mean(r['errors_log2'][reference][a] for r in valid) if valid else None,
                    wins=sum(r['errors_log2'][reference][a]<r['errors_log2'][reference]['native'] for r in valid))
                    for a in ('native','shrunk','full')}
    return dict(fit_sha256=digest,six_hour_samples=samples,observed=outcomes,summaries=summaries)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    f=sub.add_parser('fit');f.add_argument('folder',type=Path)
    s=sub.add_parser('score');s.add_argument('folder',type=Path);s.add_argument('--forecast-sha256',required=True)
    args=cli.parse_args()
    if args.action=='fit':
        save(FIT,fit(args.folder))
    else:
        save(RESULTS/'human_rna_chase_six_hour_score.json.gz',score(args.folder,args.forecast_sha256))
