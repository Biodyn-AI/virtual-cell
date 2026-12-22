"""Study 859. Independent replay from study 857 totals, no assay or prediction reads."""
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
PLAN = '02afa4bb05b8c823bab566ca2ff9a5e22b0ca86eab110c1fce0c82bd2dfc255f'
SCORING = 'ec25d74f293fd45fa02b813d173315353ac4647b48780fc0c0667dc90ab51c89'
PRIOR = '83628c781b93163c28026d9c9a238d776b950d6d36c5ab4458d79618bc6b6389'
REFERENCE = '773487e6f37345fe4f63b22fb2686bcf20b21d17c0e25be4a6b5abc53181ef8c'
NEW = ['856.'+v for v in ('programs','linear_pool','conventional','without_regulated',
       'previous_pool','regulated','direct','no_lines','fixed_noise','flat','ridge','boost','similarity')]
NOMINEE,STANDALONE = NEW[0],NEW[5]
OLD_CONTROLS = (['747.'+v for v in ('zero','median','mean','ridge','boost','flat','general_ridge',
                 'general_boost','general_flat','conventional')]+
                ['749.distal_'+v for v in ('conventional','neighbors','neighbors_none','neighbors_shifted',
                 'ridge','boost','ridge_none','boost_none')]+
                ['776.basis_conventional','776.profile_flat','776.profile_ridge','776.profile_boost'])
REQUIRED = ['GSE69822_coding','Weizmann_coding','GSE33538_coding','GSE53405_coding']


def require(condition,where):
    if not condition:
        raise ValueError(f'Study 859 mismatch in {where}')


def roster(labels):
    require(len(labels)==len(set(labels))==189 and labels[176:]==NEW
            and set(OLD_CONTROLS)<=set(labels[:176]),'methods')
    names = labels.copy()
    members = [(i,i) for i in range(len(labels))]
    for i,a in enumerate(labels):
        for j in range(i+1,len(labels)):
            for pct in (25,50,75):
                names.append(f'{pct}%:{a}+{labels[j]}')
                members.append((i,j))
    first,last = np.array(members).T
    eligible = (first!=176)&(last!=176)
    control = np.isin(labels,OLD_CONTROLS+[NEW[2],*NEW[-4:]])
    conventional = control[first]&control[last]
    masks = dict(field=eligible,historical=last<176,new=eligible&(last>=176),
                 single=eligible&(first==last),own_pairs=~eligible&(first!=last),
                 unrestricted=np.arange(len(names))!=176,controls=conventional,
                 earlier_controls=conventional&(last<176),program_only=first>176)
    require(len(names)==len(set(names))==53487,'forecast count')
    return names,{k:np.flatnonzero(mask) for k,mask in masks.items()}


def weights(width,draws):
    samples = np.random.default_rng(637).integers(width,size=width*draws).reshape(draws,width)
    samples += np.arange(draws)[:,None]*width
    counts = np.bincount(samples.ravel(),minlength=draws*width).reshape(draws,width)
    return np.vstack([np.ones(width),1-np.eye(width),counts])


def bounds(margins,caps,top):
    """For each rival, maximize mass on its worst chromosomes before better ones."""
    order = np.argsort(margins,axis=0)
    prefix = np.minimum(caps[order].cumsum(axis=0),top[:,None])
    sorted_margins = np.take_along_axis(margins,order,axis=0)
    return (np.diff(prefix,axis=0,prepend=0.)*sorted_margins).sum(0)


def engine(v,n,groups,k,draws):
    """Costs are per study before averaging. Screen only strict non-winners."""
    require(v.shape[:2]==n.shape and n.shape[1]>=2 and np.isfinite(v).all() and
            np.isfinite(n).all() and n.min()>=0 and v.min()>=0 and not v[n==0].any(),'totals')
    w = weights(n.shape[1],draws)
    point = np.zeros(v.shape[2])
    ratios,measures = [],[]
    for values,counts in zip(v,n,strict=True):
        denom = w@counts
        require(denom.min()>0,'empty draw')
        point += values.sum(0)/counts.sum()
        ratios.append(w/denom[:,None]/len(n))
        use = counts>0
        mass = (w[:,use]*counts[use])/denom[:,None]
        top = np.sort(mass,axis=1)[:,::-1].cumsum(1).max(0)
        measures.append((values[use]/counts[use,None],mass.max(0),top))
    fixed = set(range(k))
    winners,retained,subsets = {},{},{}
    for name,ids in groups.items():
        win = int(ids[point[ids].argmin()])
        fixed.add(win)
        winners[name] = win
        broad,strict = np.zeros(len(ids)),np.zeros(len(ids))
        for per_gene,caps,top in measures:
            diff = per_gene[:,ids]-per_gene[:,[win]]
            broad += diff.min(0)
            strict += bounds(diff,caps,top)
        retained[name] = int((broad<=1.e-10).sum())
        subsets[name] = ids[strict<=1.e-10]
        require(win in subsets[name],'screened winner')
    # The historical and new fields partition the field. Own pairs complete the roster.
    derived = {}
    for parent,left,right in [('field','historical','new'),('unrestricted','field','own_pairs')]:
        if parent in groups and left in groups and right in groups:
            require(np.array_equal(np.union1d(groups[left],groups[right]),groups[parent]),'partition')
            derived[parent] = left,right
            del subsets[parent]
    selected = np.unique(np.concatenate([sorted(fixed),*subsets.values()]))
    masks = {key:np.isin(selected,ids) for key,ids in subsets.items()}
    minima = {key:np.full(len(w),np.inf) for key in masks}
    columns = {}
    for start in range(0,len(selected),96):
        ids = selected[start:start+96]
        table = sum((ratio@values[:,ids]) for ratio,values in zip(ratios,v,strict=True))
        for i,j in enumerate(ids):
            if j in fixed:
                columns[j] = table[:,i].copy()
        for key,mask in masks.items():
            inside = mask[start:start+len(ids)]
            if inside.any():
                minima[key] = np.minimum(minima[key],table[:,inside].min(1))
    for parent,(left,right) in derived.items():
        minima[parent] = np.minimum(minima[left],minima[right])
    for key,j in winners.items():
        require(abs(minima[key][0]-point[j]/len(n))<1.e-11,key+' point')
    return columns,winners,retained,minima


def sizes(gains):
    return [16384,65536] if max(gains['program_only'],gains['field'])>0 else [16384]


def contrast(model,key,winner,a,b,draws,rivals):
    delta = b-a
    pct = np.divide(delta*100,b,where=b>0,out=np.full_like(delta,np.nan))
    offset = len(a)-draws
    row = dict(model=model,comparison=key,winner=winner,loss=float(a[0]),rival_loss=float(b[0]),
               rivals=rivals,gain=float(delta[0]),gain_pct=float(pct[0]) if b[0]>0 else None,
               undefined=int((b[offset:]==0).sum()),omissions=delta[1:offset].tolist(),draws=draws)
    for suffix,vec in [('',delta),('_pct',pct)]:
        cuts = np.percentile(vec[offset:],[2.5,97.5,1.25,98.75,.625,99.375])
        for i,tag in enumerate(('95','97_5','98_75')):
            for side,value in zip(('lower','upper'),cuts[2*i:2*i+2],strict=True):
                row[side+suffix+'_'+tag] = float(value) if np.isfinite(value) else None
    return row


def match(actual,expected):
    require(set(actual)==set(expected),'row keys')
    for key,value in expected.items():
        if isinstance(value,(list,float)):
            require(np.shape(actual[key])==np.shape(value) and
                    np.allclose(actual[key],value,atol=2.e-10,rtol=2.e-10),key)
        else:
            require(type(actual[key])==type(value) and actual[key]==value,key)


def decide(panels):
    labs = [panels[key] for key in REQUIRED]
    common = set.intersection(*(set(lab) for lab in labs))
    decisions = {}
    for key in sorted(common):
        wins = all(min(r['gain'],r['lower_97_5'],*r['omissions'])>0
                   for lab in labs[:2] for r in lab[key])
        guard = all(r['upper_97_5']>=0 for lab in labs[2:] for r in lab[key])
        decisions[key] = wins and guard
    return decisions


def replay(v,n,names,groups,k,runs):
    nom,regulated = names.index(NOMINEE),names.index(STANDALONE)
    point = (v.sum(1)/n.sum(1)[:,None]).mean(0)
    schedule = sizes({key:point[ids].min()-point[nom] for key,ids in groups.items()})
    require(set(runs)==set(map(str,schedule)),'repeat schedule')
    costs,winners,retained,best = engine(v,n,groups,k,max(schedule))
    out = {}
    for draws in schedule:
        end = 1+n.shape[1]+draws
        expected = {}
        for j in (nom,regulated):
            competitors = costs.keys() if j==nom else range(k-len(NEW),k)
            for i in competitors:
                if i!=j:
                    expected[names[j],names[i]] = contrast(names[j],names[i],names[i],
                                                            costs[j][:end],costs[i][:end],draws,1)
        for key,ids in groups.items():
            row = contrast(NOMINEE,key,names[winners[key]],costs[nom][:end],best[key][:end],draws,len(ids))
            expected[NOMINEE,key] = dict(row,retained=retained[key])
        rows = runs[str(draws)]
        require(len(expected)==len(rows),'contrast count')
        for saved in rows:
            key = saved['model'],saved['comparison']
            require(key in expected,'missing or repeated row')
            fresh = expected.pop(key)
            match(saved,fresh)
            out.setdefault('/'.join(key),[]).append(fresh)
    return out


def digest(path):
    require(path.is_file() and path.resolve()==path,'absolute path')
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def document(path,pin):
    def unique(pairs):
        items = dict(pairs)
        require(len(items)==len(pairs),'duplicate JSON key')
        return items
    require(digest(path)==pin,path.name+' digest')
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as stream:
        return json.load(stream,object_pairs_hook=unique)


def check_table(scores,key,panel,names,earlier):
    path = scores/(key+'.npz')
    require(digest(path)==panel['totals'],key+' totals digest')
    with np.load(path,allow_pickle=False) as table:
        require(sorted(table.files)==['chromosome','counts','series','values'],key+' keys')
        counts,values = table['counts'],table['values']
        series,chrom = table['series'].tolist(),table['chromosome'].tolist()
    require(series==panel['series']==earlier['series'] and sorted(set(chrom))==chrom
            and chrom==panel['chromosomes']==earlier['chromosomes'] and counts.dtype.kind in 'iu'
            and counts.shape==(len(series),len(chrom)) and values.dtype==np.float64
            and values.shape==(*counts.shape,len(names))
            and counts.sum(1).tolist()==panel['observations']==earlier['observations'],key+' axes')
    # The same constituent cannot change costs or denominators in a pooled panel.
    if len(series)>1:
        for i,s in enumerate(series):
            with np.load(scores/(s+'_coding.npz'),allow_pickle=False) as individual:
                require(individual['chromosome'].tolist()==chrom and
                        np.array_equal(individual['values'][0],values[i]) and
                        np.array_equal(individual['counts'][0],counts[i]),s+' pooled')
    return values,counts


def check_summary(scores,report):
    for key in ('metrics','summary'):
        require(digest(scores/(key+'.csv'))==report[key],key+' digest')
    with (scores/'summary.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        for key,panel in report['panels'].items():
            for rows in panel['runs'].values():
                for row in rows:
                    flat = dict(endpoint=key,**row)
                    gaps = flat.pop('omissions')
                    flat.update(omission_min=min(gaps),omission_positive=sum(x>0 for x in gaps))
                    saved = next(reader,None)
                    require(saved is not None and set(flat)<=set(saved) and
                            all(v==('' if flat.get(k) is None else str(flat[k])) for k,v in saved.items()),
                            'summary row')
        require(next(reader,None) is None,'extra summary row')


def run(scores,receipt,issued,comparison):
    scores = Path(scores)
    require(digest(REPO/'docs/repeat_systems_egf_programs_review_plan.md')==PLAN
            and digest(REPO/'docs/repeat_systems_egf_programs_test_plan.md')==SCORING,'plans')
    previous = document(REPO/'results/systems_response_basis_comparisons.json.gz',PRIOR)
    joined = document(Path(receipt),issued)
    report = document(scores/'comparisons.json.gz',comparison)
    labels = previous['names']+NEW
    names,groups = roster(labels)
    require(previous['study']==777 and previous['methods']==len(groups['historical'])
            and joined['study']==856 and joined['prior']==previous['issued']
            and joined['context']==REFERENCE and joined['source']==previous['sources']==report['sources']
            and joined['key']=='join' and sorted(joined['inputs'])==list('0123')
            and joined['names']==[x[4:] for x in NEW] and joined['nominee']=='programs'
            and joined['shape']==[13,19301,17],'forecast lineage')
    require(report['study']==857 and report['seed']==637 and report['plan']==SCORING
            and report['issued']==issued and report['previous']==PRIOR and report['names']==labels
            and report['methods']==len(names) and set(report['panels'])==set(previous['panels'])
            and len(report['panels'])==8,'857 lineage')
    check_summary(scores,report)
    summaries,panels = {},{}
    for key,panel in report['panels'].items():
        v,n = check_table(scores,key,panel,names,previous['panels'][key])
        checked = replay(v,n,names,groups,len(labels),panel['runs'])
        panels[key] = checked
        summaries[key] = dict(totals=panel['totals'],runs={k:len(rows) for k,rows in panel['runs'].items()},
                              field=checked[NOMINEE+'/field'],unrestricted=checked[NOMINEE+'/unrestricted'])
        print('Checked',key,summaries[key]['runs'],file=sys.stderr,flush=True)
    decisions = decide(panels)
    require(report['decisions']==decisions and all(type(b) is bool for b in report['decisions'].values()),
            'qualification')
    require(digest(scores/'comparisons.json.gz')==comparison and digest(Path(receipt))==issued and
            all(digest(scores/(key+'.npz'))==panel['totals'] for key,panel in report['panels'].items()),
            'changed during replay')
    return dict(study=859,plan=PLAN,program=digest(Path(__file__)),issued=issued,comparison=comparison,
                prior=PRIOR,scoring=SCORING,verified=True,seed=637,nominee=NOMINEE,standalone=STANDALONE,
                groups={k:len(v) for k,v in groups.items()},panels=summaries,decisions=decisions)


if __name__=='__main__':
    print(json.dumps(run(*sys.argv[1:]),sort_keys=True,allow_nan=False,indent=2))
