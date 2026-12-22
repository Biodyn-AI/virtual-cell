"""Study 788. Paired, site-specific assessment of held-chromosome HaCaT forecasts."""
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_profile_shape_test as old
from scripts import systems_hacat_predictions as issue
from scripts import systems_hacat_split as split
from scripts.systems_promoters_issue import digest, inventory, REPO, resources
from vhcell.systems_comparison import averages
from vhcell.systems_field import losses
from vhcell.systems_source_field import compare, draws_for, screen, summary

SITES = ('Nanyang','Emory')
PLAN = '514ddb3aee9414095165d06cdb8e2503034e20a2d53fe88a7801d19d73b20a29'
AXES = ('genes','chromosome','fold')
SIZES = (16384,65536)
NOMINEE = '784.shape'
PAIR = '75%:784.shape_no_hinges+784.shape_net'
SEED = 637
PRIMARY = ('unrestricted','field')
REPEAT = (*PRIMARY,'refits_all','current','profiles','shapes')


def field(individuals,nominee):
    """Keep 785 intact and distinguish direct, refitted and mixed inputs."""
    if nominee!=old.NOMINEE:
        raise ValueError('Different nomination')
    labels,spec,groups = old.field(individuals)
    a,b = np.array([s[:2] for s in spec]).T
    for kind,source,mask in (
            ('refits_all','unrestricted',a>=102),
            ('refits_single','single',a>=102),
            ('direct','field',b<102),
            ('hybrid','field',(a<102)&(b>=102))):
        ids = groups[source]
        groups[kind] = ids[mask[ids]]
    return labels,spec,groups


def pair_groups(labels,spec,groups):
    a = np.array([row[0] for row in spec])
    others = np.arange(len(spec))!=labels.index(PAIR)
    return dict(unrestricted=np.flatnonzero(others),refits_all=np.flatnonzero(others&(a>=102)),
                single=np.arange(185),controls=groups['controls'],matched=groups['matched'])


def validate_targets(truth,min_rows=10000,min_chromosomes=20):
    y = truth['y']
    missing = np.isnan(y)
    if (y.ndim!=1 or y.shape!=truth['chromosome'].shape or np.isinf(y).any()
            or (~missing).sum()<min_rows or len(set(truth['chromosome'][~missing]))<min_chromosomes):
        raise ValueError('Invalid assessment coverage')
    for key in ('omit','single'):
        values = truth[key]
        if (values.shape!=(3,len(y)) or np.isinf(values).any()
                or not (np.isnan(values)==missing[None,:]).all()):
            raise ValueError('Incomplete replicate coverage')


def totals(y,pred,chrom,spec):
    roster = sorted(set(chrom[np.isfinite(y)].tolist()))
    values,counts = losses(y[:,None],pred[:,:,None],chrom,roster,spec)
    return values[None],counts[None],roster


def repeat(rows,nominee):
    return any(r['model'] in (nominee,PAIR) and r['comparison'] in REPEAT and r['gain']>0 for r in rows)


def passes(runs,level):
    records = {}
    for rows in runs.values():
        for r in rows:
            records.setdefault(r['model']+'/'+r['comparison'],[]).append(r)
    return {k:all(min(r['gain'],r['lower_'+level],*r['omissions'])>0 for r in items)
            for k,items in records.items() if len(items)==len(runs)}


def joint(decisions):
    if set(decisions)!=set(SITES):
        raise ValueError('Both independent laboratories are required')
    common = set.intersection(*(set(d) for d in decisions.values()))
    return {k:all(d[k] for d in decisions.values()) for k in sorted(common)}


def search_tail(gains):
    """Repeated-search sensitivity. Never extrapolate beyond bootstrap resolution."""
    factors = (2,4,10,100,185,1000,51245)
    tails = {str(k):.0125/k for k in factors}
    draws = len(gains)
    return dict(nonpositive=int((gains<=0).sum()),minimum=float(gains.min()),
                resolution=1/draws,expected={k:draws*q for k,q in tails.items()},
                lower={k:float(np.quantile(gains,q)) if draws*q>=1 else None
                       for k,q in tails.items()})


def tail_check(v,n,ids,idx,winner,draws):
    """Independently recover the selected margin on the same primary draws."""
    weights = draws_for(n.shape[1],draws,SEED)[-draws:]
    candidates = screen(v,n,ids,winner)
    best = np.full(draws,np.inf)
    for start in range(0,len(candidates),32):
        block = candidates[start:start+32]
        np.minimum(best,averages(v[:,:,block],n,weights).min(1),out=best)
    return best-averages(v[:,:,[idx]],n,weights)[:,0]


def contests(v,n,labels,individuals,groups,nominee,draws,second=None):
    """Compute full paired intervals, saving the reselected winner of every omission."""
    k = len(individuals)
    rivals = {nominee:groups}
    if second is not None:
        # compare expects fixed candidates first. Move the prespecified secondary
        # there and translate group indices, keeping original order within ties.
        pair = labels.index(PAIR)
        order = np.r_[np.arange(k),pair,np.arange(k,pair),np.arange(pair+1,len(labels))]
        moved = np.argsort(order)
        rivals = {name:{key:moved[ids] for key,ids in g.items()}
                  for name,g in ((nominee,groups),(PAIR,second))}
        labels = [labels[i] for i in order]
        v = v[:,:,order]
        k += 1
    comparison = compare(v,n,labels,k,rivals,draws,SEED,chunk=32)
    rows = [r for key in rivals for r in comparison[key]]
    weights = 1.-np.eye(n.shape[1])
    omitted = averages(v,n,weights)
    for r in rows:
        groups = rivals[r['model']]
        idx = labels.index(r['model'])
        key = r['comparison']
        if key not in groups:
            continue
        ids = groups[key]
        selected = ids[omitted[:,ids].argmin(1)]
        gains = omitted[np.arange(len(selected)),selected]-omitted[:,idx]
        np.testing.assert_allclose(gains,r['omissions'],atol=1.e-12,rtol=0.)
        r['omission_winners'] = [labels[j] for j in selected]
        if key in PRIMARY and r['gain']>0:
            tail = tail_check(v,n,ids,idx,labels.index(r['winner']),draws)
            np.testing.assert_allclose(np.quantile(tail,.0125),r['lower_97_5'],atol=1.e-12,rtol=0.)
            r['search_sensitivity'] = search_tail(tail)
    return rows


def reference(y,single,chrom,roster,v,n,idx,nominee,draws):
    """Compare the held sample with its complementary two-replicate target only."""
    ref = np.array([np.nansum(abs(single[chrom==c]-y[chrom==c])) for c in roster])
    loss = np.stack((v[0,:,idx],ref),axis=-1)[None]
    scores = averages(loss,n,draws_for(len(roster),draws,SEED))
    return summary(nominee,'single_replicate','single_replicate',1,*scores.T,draws)


def parents(key,links,seen):
    pairs = [''.join(p) for p in combinations('0123',2)]
    expected = list('0123') if key=='join' else [p for p in pairs if key in p and len(key)==1]
    if sorted(links)!=expected or any(seen.setdefault(k,v)!=v for k,v in links.items()):
        raise ValueError('Inconsistent forecast dependency')


def require_note(note,signature):
    if any(note.get(key)!=value for key,value in signature.items()):
        raise ValueError('Unregistered source, code, lock or forecast')


def check_fold(packet,meta,bank,key,names,offset):
    for axis,expected in meta.items():
        np.testing.assert_array_equal(packet[axis],expected)
    np.testing.assert_array_equal(packet['names'],names)
    ids = np.flatnonzero(np.isin(meta['fold'],list(map(int,key))))
    np.testing.assert_array_equal(packet['ids'],ids)
    values = packet['log2_change']
    shape = (len(names),len(ids)) + ((17,) if len(key)==2 else ())
    if values.shape!=shape or not np.isfinite(values).all():
        raise ValueError('Incomplete held forecasts')
    if len(key)==1:
        np.testing.assert_array_equal(values,bank[offset:,ids])


def predictions(home,pin,split_pin):
    """Rebuild the chain from the join to each of the six double exclusions."""
    seen = {'join':pin}
    signature = dict(study=787,plan=issue.PLAN,code=issue.stamp(),site=home.name,
                     source=issue.SOURCE,split=split_pin,nominee=NOMINEE)
    for key in ('join',*issue.OUTER,*issue.PAIRS):
        resources()
        folder = issue.folder(home,key)
        path = inventory(folder,seen[key],['predictions.npz'])['predictions.npz']
        note = json.loads((folder/'issued.json').read_bytes())
        names = issue.NAMES if key=='join' else (issue.BASE if key in issue.PAIRS else issue.REFITS)
        require_note(note,dict(signature,key=key,names=list(names)))
        parents(key,note['inputs'],seen)
        with np.load(path,allow_pickle=False) as packet:
            if key=='join':
                meta = {k:packet[k] for k in AXES}
                np.testing.assert_array_equal(packet['names'],names)
                np.testing.assert_array_equal(meta['fold'],split.folds(meta['chromosome']))
                bank = packet['log2_change']
                if (any(v.shape!=(19301,) for v in meta.values()) or len(set(meta['genes']))!=19301
                        or set(meta['fold'])!=set(range(4)) or not np.isfinite(bank).all()
                        or bank.shape!=(185,19301)):
                    raise ValueError('Malformed prediction join')
            else:
                check_fold(packet,meta,bank,key,names,102)
    return meta,bank,seen


def frozen(dest,split_pin):
    """The authenticated split binds both the 787 and 788 pre-acquisition locks."""
    forecasts = dest.parent/'2026-12-18-systems-hacat-predictions'
    source = dest.parent/'2026-12-18-systems-hacat-split'/'issued'
    locks = {'787':digest(forecasts/'frozen.sha256'),'788':digest(dest/'frozen.sha256')}
    inventory(source,split_pin,[])
    note = json.loads((source/'issued.json').read_bytes())
    require_note(note,dict(study=786,plan=split.PLAN,code=split.stamp(),source=split.SOURCE,
                           design=split.DESIGN,synthetic=False,locks=locks))
    for manifest,base in [('frozen.sha256',dest),('code.sha256',REPO)]:
        for line in (dest/manifest).read_text().splitlines():
            pin,path = line.split('  ',1)
            if digest(split.safe(base,path))!=pin:
                raise ValueError('Changed frozen archive member')
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_hacat_test_plan.md')!=PLAN
            or issue.NOMINEE!=NOMINEE or issue.SPLIT_PLAN!=split.PLAN):
        raise ValueError('Different registered protocol')
    return source,forecasts,locks


def load(dest,split_pin,sites):
    source,forecasts,locks = frozen(dest,split_pin)
    banks,parents_by_site = {},{}
    for site in SITES:
        axes,banks[site],parents_by_site[site] = predictions(forecasts/site,sites[site],split_pin)
        if site==SITES[0]:
            common = axes
        else:
            for key in common:
                np.testing.assert_array_equal(common[key],axes[key])
            np.testing.assert_array_equal(banks[site][:102],banks[SITES[0]][:102])
    # Never open a target until both complete forecast chains have been verified.
    filenames = {s:s+'_test.npz' for s in SITES}
    paths = inventory(source,split_pin,list(filenames.values()))
    targets = {}
    for site,file in filenames.items():
        with np.load(paths[file],allow_pickle=False) as saved:
            for k in common:
                np.testing.assert_array_equal(saved[k],common[k])
            if set(saved.files)!=set(AXES)|{'y','single','omit'}:
                raise ValueError('Unexpected assessment schema')
            targets[site] = dict(saved)
        validate_targets(targets[site])
    return banks,targets,locks,parents_by_site


def panel(folder,key,y,pred,chrom,members,labels,spec,main,second,single=None):
    """Score one full or reduced outcome. Both candidates always remain fixed."""
    resources()
    v,n,roster = totals(y,pred,chrom,spec)
    path = folder/(key+'.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream,chromosome=roster,counts=n,values=v)
    metrics = [dict(endpoint=key,model=name,**old.local.metrics(y,p))
               for name,p in zip(members,pred,strict=True)]
    if single is not None:
        metrics.append(dict(endpoint=key,model='single_replicate',**old.local.metrics(y,single)))
    k = len(members)
    runs = {}
    for draws in SIZES:
        resources()
        rows = contests(v,n,labels,members,main,NOMINEE,draws,second)
        rows.extend(compare(v[:,:,:k],n,members,k,{old.NET:{}},draws,SEED,chunk=32)[old.NET])
        if single is not None:
            for candidate in (NOMINEE,PAIR):
                rows.append(reference(y,single,chrom,roster,v,n,labels.index(candidate),candidate,draws))
        runs[str(draws)] = rows
        if not repeat(rows,NOMINEE):
            break
    result = dict(observations=int(n.sum()),zeros=int((y==0).sum()),chromosomes=roster,
                  totals=digest(path),runs=runs,
                  decisions={level:passes(runs,level) for level in ('97_5','98_75')})
    return result,metrics


def decisions(panels):
    report = {}
    for level in ('97_5','98_75'):
        full = joint({s:panels[s]['decisions'][level] for s in SITES})
        omissions = [panels[s+'_omit'+str(j)]['decisions'][level] for s in SITES for j in (1,2,3)]
        common = set.intersection(*(set(d) for d in omissions))
        report[level] = dict(full=full,all_omitted={k:all(d[k] for d in omissions) for k in sorted(common)})
    report['primary'] = report['97_5']['full'][NOMINEE+'/unrestricted']
    report['secondary'] = report['98_75']['full'][PAIR+'/unrestricted']
    report['simultaneous'] = all(report['98_75']['full'][k+'/unrestricted'] for k in (NOMINEE,PAIR))
    return report


def assess(dest,split_pin,nanyang,emory):
    members = issue.NAMES
    labels,spec,main = field(members,NOMINEE)
    second = pair_groups(labels,spec,main)
    banks,targets,locks,links = load(dest,split_pin,dict(zip(SITES,(nanyang,emory))))
    folder = dest/'scores'
    folder.mkdir()
    groups = {model:{k:ids.tolist() for k,ids in g.items()} for model,g in [(NOMINEE,main),(PAIR,second)]}
    report = dict(study=788,plan=PLAN,split=split_pin,locks=locks,issued=links,seed=SEED,
                  names=members,methods=len(labels),labels=labels,groups=groups,panels={})
    records,diagnostics = [],[]
    for site in SITES:
        t = targets[site]
        outcomes = [(site,t['y'],None)]+[(site+'_omit'+str(j+1),t['omit'][j],t['single'][j])
                                         for j in range(3)]
        for key,y,single in outcomes:
            result,metrics = panel(folder,key,y,banks[site],t['chromosome'],members,labels,spec,
                                   main,second,single)
            report['panels'][key] = result
            diagnostics.extend(metrics)
            for rows in result['runs'].values():
                for r in rows:
                    row = {k:v for k,v in r.items() if k not in ('omissions','omission_winners','search_sensitivity')}
                    row.update(endpoint=key,omission_min=min(r['omissions']),
                               omission_positive=sum(x>0 for x in r['omissions']))
                    records.append(row)
            print('Scored',key,flush=True)
    frozen(dest,split_pin)
    report['decisions'] = decisions(report['panels'])
    report['summary'] = old.local.csv_table(folder/'summary.csv',records)
    report['metrics'] = old.local.csv_table(folder/'metrics.csv',diagnostics)
    path = folder/'comparisons.json.gz'
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
        stream.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Complete',digest(path),flush=True)


if __name__=='__main__':
    assess(Path(sys.argv[1]).resolve(),*sys.argv[2:])
