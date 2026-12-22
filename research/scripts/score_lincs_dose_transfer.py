"""Score frozen MCF10A dose forecasts against measured, plate-matched LINCS landmark profiles."""
import argparse
import gzip
from math import isfinite,log2
from pathlib import Path
from statistics import mean,median

from freeze_lincs_drug_dose import FREEZE
from score_flat90_transfer import RESULTS,read_json,require,save,sha

DIGEST='4361a40815ba86bba1e6cc740c8ffa794ef6f8c072e5c89361363ef31391d747'
LEVEL2_SHA='b574ea1e0147e72515b229017da3928f42ef2cbfcbef94b0e6bd8aef6e681868'
ARMS=('dose_mixture','fixed_mixture','homogeneous','constant')


def l2_wells(path,design):
    require(sha(path)==LEVEL2_SHA,'Unexpected Level 2 release')
    expected={w:(p['hours'],dose) for p in design['plates'].values()
              for dose,w in [(None,w) for w in p['DMSO']]+list(p['drug'].items())}
    genes={}
    probes={}
    nonpositive=0
    with gzip.open(path,'rt') as f:
        require(f.readline().strip()=='#1.3' and f.readline().split()==['978','78980','11','11'],'GCT Level 2 dimensions')
        header=f.readline().rstrip().split('\t')
        meta={}
        for _ in range(11):
            row=f.readline().rstrip('\n').split('\t')
            meta[row[0].strip()]=row
        selected={}
        for i in range(12,len(header)):
            well=meta['det_plate'][i]+':'+meta['det_well'][i]
            if well not in expected:
                continue
            hours,dose=expected[well]
            require(well not in selected and meta['CL_Name'][i]=='MCF10A' and float(meta['SM_Time'][i])==hours
                    and meta['SM_Time_Unit'][i]=='h','L2 cell, time or duplicate well')
            if dose is None:
                require(meta['SM_Name'][i]=='DMSO' and meta['SM_Pert_Type'][i]=='ctl_vehicle','L2 vehicle identity')
            else:
                require(meta['SM_Name'][i]=='gefitinib' and float(meta['SM_Dose'][i])==float(dose)
                        and meta['SM_Dose_Unit'][i]=='um','L2 drug or concentration identity')
            selected[well]=i
        require(selected.keys()==expected.keys(),'One or more registered wells absent from Level 2')
        for line in f:
            row=line.rstrip('\n').split('\t')
            require(len(row)==len(header) and row[header.index('pr_is_lmark')]=='1','Unrecognized landmark row')
            gene=row[header.index('pr_gene_id')]
            require(gene not in genes,'Duplicate landmark Entrez identifier')
            probes[gene]=(row[0],row[header.index('pr_gene_symbol')])
            measurements={}
            for well,i in selected.items():
                x=float(row[i])
                if isfinite(x) and x>0:
                    measurements[well]=log2(x)
                else:
                    nonpositive+=1
            genes[gene]=measurements
    for symbol,identifier in design['gene_to_entrez'].items():
        require(probes[identifier][1]==symbol,'Level 2 landmark symbol and Entrez ID disagree')
    require(len(genes)==978,'Incomplete landmark roster')
    return genes,dict(nonpositive_or_missing=nonpositive,landmarks=len(genes),well_count=len(expected),
                      registered_probe_ids={s:probes[g][0] for s,g in design['gene_to_entrez'].items()})


def plate_contrasts(genes,plates):
    raw,centered={},{}
    for plate,p in plates.items():
        raw[plate],centered[plate]={},{}
        for dose,well in p['drug'].items():
            observed={}
            for gene,readings in genes.items():
                # Preserve a contracted control set only if every registered control has a reading.
                if well in readings and all(w in readings for w in p['DMSO']):
                    observed[gene]=readings[well]-median(readings[w] for w in p['DMSO'])
            require(bool(observed),'No matched positive landmark profiles')
            middle=median(observed.values())
            raw[plate][dose]=observed
            centered[plate][dose]={g:x-middle for g,x in observed.items()}
    return raw,centered


def summarize(roster,observed,predictions):
    individual={}
    for g in roster:
        if g not in observed or not all(isfinite(v) for v in observed[g]):
            continue
        individual[g]={a:mean(abs(y-p) for y,p in zip(observed[g],v[g])) for a,v in predictions.items()}
    return dict(genes=individual,scores={a:dict(n=len(individual),mae=mean(r[a] for r in individual.values())
                if individual else None,wins=sum(r[a]<r['constant'] for r in individual.values())) for a in predictions})


def assessment(design,plate_curves):
    panels={'all':design['native_genes'],'persistent':design['persistent'],'MYC':['MYC']}
    symbols=design['gene_to_entrez']
    doses=design['doses_uM']
    clocks=[(h,d) for h in design['hours'] for d in doses]
    observed={}
    per_plate={}
    for (h,d) in clocks:
        dose=str(d)
        matching=[p for p in plate_curves if design['plates'][p]['hours']==h]
        require(len(matching)==3,'Missing one of three replicate plates')
        for symbol,identifier in symbols.items():
            if all(identifier in plate_curves[p][dose] for p in matching):
                observed.setdefault(symbol,{})[h,d]=median(plate_curves[p][dose][identifier] for p in matching)
        for p in matching:
            per_plate.setdefault(p,{}).update({(symbol,d):plate_curves[p][dose][identifier] for symbol,identifier
                                   in symbols.items() if identifier in plate_curves[p][dose]})
    def score_subset(subset,obs):
        vals={g:[v[c] for c in subset] for g,v in obs.items() if all(c in v for c in subset)}
        arms={a:{g:[design['forecasts'][str(h)][str(d)]['log2_vs_untreated'][g][a] for h,d in subset] for g in vals}
              for a in ARMS}
        return {k:summarize(roster,vals,arms) for k,roster in panels.items()}
    summary={'all':score_subset(clocks,observed)}
    directions={}
    by_plate={}
    for h in design['hours']:
        subset=[(h,d) for d in doses]
        summary[str(h)+'h']=score_subset(subset,observed)
        for d in doses:
            summary[f'{h}h_{d:g}uM']=score_subset([(h,d)],observed)
        for p,r in per_plate.items():
            if design['plates'][p]['hours']==h:
                obs={g:{(h,d):r[g,d] for d in doses if (g,d) in r} for g in symbols}
                by_plate[p]=score_subset(subset,obs)
        lo,hi=doses[0],doses[-1]
        diff={}
        for g,v in observed.items():
            if (h,hi) not in v or (h,lo) not in v:
                continue
            f=design['forecasts'][str(h)]
            model=f[str(hi)]['log2_vs_untreated'][g]['dose_mixture']-f[str(lo)]['log2_vs_untreated'][g]['dose_mixture']
            change=v[h,hi]-v[h,lo]
            diff[g]=dict(observed=change,modeled=model,same_sign=bool(model*change>0) if abs(model)>1e-8 and abs(change)>1e-8 else None)
        directions[str(h)]=diff
    return dict(summaries=summary,by_plate=by_plate,high_minus_low=directions,
                plate_log2_vs_vehicle={p:{d:{g:v[identifier] for g,identifier in symbols.items() if identifier in v}
                                       for d,v in cols.items()} for p,cols in plate_curves.items()})


def score(source,level):
    require(sha(FREEZE)==DIGEST,'Numerical drug dose forecast changed')
    design=read_json(FREEZE)
    if level==2:
        genes,identity=l2_wells(source,design)
    else:
        release=read_json(source)
        genes=release['genes']
        identity=release['sources']
        require(set(genes)==set(design['gene_to_entrez'].values()),'Incomplete or inferred Level 3 target roster')
    raw,centered=plate_contrasts(genes,design['plates'])
    stats={'primary':assessment(design,raw)}
    if level==2:
        stats['landmark_centered']=assessment(design,centered)
    return dict(level=level,source_sha256=sha(source),forecast_sha256=DIGEST,scorer_sha256=sha(Path(__file__)),
                metadata=identity,analyses=stats)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('--level',type=int,choices=(2,3),required=True)
    args=cli.parse_args()
    save(RESULTS/f'lincs_gefitinib_level{args.level}_score.json.gz',score(args.source,args.level))
