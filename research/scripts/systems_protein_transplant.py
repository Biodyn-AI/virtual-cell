"""972. Transfer only population effects supported by both protein architectures."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scripts import systems_protein_gradients as gradient
from scripts.five_expected_rank_run import checked,check,read,write,digest,pressure


source,prior,base,ceiling = gradient.source,gradient.prior,gradient.base,gradient.ceiling
NETWORK = prior.BASE/'2026-12-19-systems-protein-resampling'
PARENT = prior.BASE/'2026-12-19-systems-protein-gradients'
PINS = ["5fbbfcfc258d98dc7bfe07c0a71c361cd30b5322bc956732177821dc2fb2eb5f","77ce5397d40aa3d0b794e1679b6c67bc0b81260b02b491c076238f124dc6b23c","599012c09340c1d7baf76dc523f500b42ce106f3d4978565ef016fdbf309ba59"]
PLAN = 'a54ca921e77bd84cd44fd8394ea926f913d5bd47811c957b2920bfc56aa08eaf'
RAW = ['resampling971/'+str(k) for k in (5964,6964,7964,'prior','displaced','natural','permuted','shift')]
NAMES = ['transplant972']+['transplant972/'+k for k in
         ('full','reverse','first','second','mean','permuted','relative')]+RAW
INDEX = 277
REQUIRED = ['full','previous','adaptive_joint',NAMES[6],NAMES[3],NAMES[4]]


def agreement(x,y):
    return np.where(x*y>0,np.sign(x)*np.minimum(abs(x),abs(y)),0.)


def estimate(anchor,first,second):
    a,b = first[-1]-first[-3],second[-1]-second[-3]
    change = agreement(a,b)
    random = agreement(first[-2]-first[-3],second[-2]-second[-3])
    relative = agreement(first[-1]-first[-2],second[-1]-second[-2])
    adjustments = (change,4*change,-change,a,b,(a+b)/2,random,relative)
    ranks = np.stack([source.project(anchor+.25*d) for d in adjustments])
    return np.concatenate([ranks,second])


def network(site,root,record,labels):
    key = site+'.npz'
    with np.load(checked(root/key,record['files'][key])) as f:
        np.testing.assert_array_equal(f['names'],labels)
        return list(zip(np.split(f['ids'],f['ends'][:-1]),np.split(f['pred'],f['ends'][:-1],axis=1),strict=True))


def issue(root,lock,network_pin):
    sites = source.site_map()
    older = read(checked(source.RAW/'issued.json',source.ISSUE))
    new = read(checked(NETWORK/'issued.json',network_pin))
    check(new['names']==RAW and new['sites']==list(sites) and new['study']==971 and new['steps']==4000
          and new['plan']=='02b656038d9f78c68133c47f571594c677250d0241dae45fe5ec9dc0a1053572'
          and new['training']==older['training'],'Network')
    files = {}
    count = 0
    for i,pair in enumerate(base.PAIRS):
        folder = source.old.old.ROOT/str(i)
        parent = read(checked(folder/'issued.json',source.old.source.states.ISSUED[i]))
        check(parent['pair']==list(pair) and set(parent['allowed'])==set(sites)-set(pair)
              and parent['methods'][0]=='adaptive_joint','875 exclusions')
        for site in pair:
            first = network(site,source.RAW,older,source.NETWORKS)
            second = network(site,NETWORK,new,RAW)
            for (key,pin),(ids,x),(cells,y) in zip(sites[site].items(),first,second,strict=True):
                np.testing.assert_array_equal(ids,cells)
                with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as archive:
                    np.testing.assert_array_equal(archive['ids'],ids)
                path = root/(key+'.npz')
                with np.load(checked(folder/path.name,parent['files'][path.name])) as f:
                    np.testing.assert_array_equal(f['ids'],ids)
                    anchor = f['pred'][0]
                np.testing.assert_allclose(source.project(anchor),anchor,rtol=0.,atol=2.e-12)
                pred = estimate(anchor,x,y)
                check(pred.shape==(16,len(ids),6) and pred.min()>=0 and pred.max()<=1,'Ranks')
                np.testing.assert_allclose(pred.mean(1),.5,rtol=0.,atol=2.e-12)
                with path.open('xb') as f:
                    np.savez(f,pred=pred,ids=ids)
                files[path.name] = digest(path)
                count += len(ids)
            print(site,count,flush=True)
    check(count==107323 and len(files)==140,'Roster')
    return write(root/'issued.json',dict(study=972,names=NAMES,lock=lock,files=files,cells=count,
                 network=network_pin,earlier=source.ISSUE,baseline=source.old.source.states.ISSUED))


def fields(methods):
    labels,spec = prior.model.field(methods)
    i,j = spec[:,:2].astype(int).T
    public = np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k = np.arange(len(labels))
    check(methods[INDEX:]==NAMES and (j<INDEX).sum()==114955 and len(methods)==293,'Field')
    return labels,spec,dict(previous=k[j<INDEX],full=k[k!=INDEX],eligible=k[(i!=INDEX)&(j!=INDEX)],
                            single=k[:INDEX],individuals=k[(i==j)&(i!=INDEX)],public=k[public[i]&public[j]])


def evaluate(panel,site_id,labels,groups,historical,sampled):
    point = panel.mean(0)
    plan = {d:ceiling.counts(len(panel),site_id,d) for d in ceiling.DRAWS}
    def contrast(j,columns,contest):
        best = columns[point[columns].argmin()]
        rank = 1+int((point[columns]<point[j]).sum())
        return base.contrast(panel[:,j],labels[best],rank,len(columns),*contest,plan)
    def assess(ids):
        b,o,_,r = ceiling.rivals(np.ascontiguousarray(panel[:,ids]),site_id,sampled,ceiling.DRAWS)
        return b,o,r
    # Each step enlarges a nested comparison while retaining per-draw reselection.
    cache = {}
    for key,prior_key in [('previous',None),('eligible','previous'),('full','eligible')]:
        if prior_key is None:
            cache[key] = assess(groups[key])
        else:
            p = cache[prior_key]
            b,o,r = assess(np.setdiff1d(groups[key],groups[prior_key]))
            cache[key] = min(p[0],b),np.minimum(p[1],o),{k:np.minimum(p[2][k],v) for k,v in r.items()}
    rows = {k:contrast(INDEX,ids,cache[k] if k in cache else assess(ids)) for k,ids in groups.items()}
    for k in ['adaptive_joint','repeat960','population965','gradient970',*NAMES[1:]]:
        rows[k] = base.fixed(panel[:,INDEX],panel[:,labels.index(k)],k,plan)
    path = ceiling.ROOT/'analysis'/(prior.SITES[site_id]+'.npz')
    with np.load(checked(path,historical['file'])) as f:
        draws = {d:f[str(d)] for d in ceiling.DRAWS}
    rows['historical'] = base.contrast(panel[:,INDEX],historical['winner'],None,236215,
                       historical['best'],historical['omitted'],draws,plan)
    for k in NAMES:
        rows['previous/'+k] = contrast(labels.index(k),groups['previous'],cache['previous'])
    for k in [*RAW[:-1],'twins959/single','twins959/full','mixtures964/shift','mixtures964/natural','adaptive_joint']:
        rows['raw/'+k] = base.fixed(panel[:,292],panel[:,labels.index(k)],k,plan)
    return rows


def decision(results):
    def passes(r):
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0.
    def verdict(groups):
        positive = [s for s,r in results.items() if all(passes(r[k]) for k in groups)]
        adverse = [s for s,r in results.items() if any(v['97.5'][1]<0 for k in groups
                   for v in r[k]['absolute'].values())]
        pairs = [p for p in base.PAIRS if set(p)<=set(positive)]
        return dict(sites=positive,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**verdict(REQUIRED[:2]),attribution=verdict(REQUIRED))


def score(root,lock,pin,previous):
    sites = source.site_map()
    note = read(checked(root/'issued.json',pin))
    check(note['names']==NAMES and note['lock']==lock and note['cells']==107323,'Issue')
    check(set(note['files'])=={key+'.npz' for roster in sites.values() for key in roster},'Participants')
    for file,sha in note['files'].items():
        checked(root/file,sha)
    before = json.loads(gzip.decompress(checked(PARENT/'scores/summary.json.gz',previous).read_bytes()))
    check(before['pairs']==PINS and before['parents']==gradient.PINS,'Previous study')
    for i,sha in enumerate(PINS):
        folder = PARENT/str(i)
        r = read(checked(folder/'issued.json',sha))
        check(r['pair']==list(base.PAIRS[i]) and r['parent']==gradient.PINS[i],'Earlier split')
        for path,stamp in r['files'].items():
            checked(folder/path,stamp)
    methods = before['methods']+NAMES
    names,spec,groups = fields(methods)
    sampled = prior.load_module(source.old.ROOT/'fast.py',prior.FAST).sampled
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',base.EARLIER)) as f:
        stress = json.load(f)['sites']
    reader = base.reader()
    dest = root/'scores'
    dest.mkdir()
    results,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = np.empty((len(people),len(names)))
        for j,key in enumerate(people):
            with np.load(root/(key+'.npz')) as f:
                ids,new = f['ids'],f['pred']
            path = str(i//2)+'/'+key+'.npz'
            parts = []
            for folder in (base.ROOT,source.old.old.ROOT,source.old.source.states.ROOT,
                           source.old.ROOT,gradient.PARENT,PARENT):
                with np.load(folder/path) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    parts.append(f['pred'])
            truth = base.targets(reader,prior.SITES,site,key)
            panel[j] = prior.model.losses(np.concatenate([*parts,new]),truth,spec).mean(0)
        original = np.load(checked(PARENT/'scores'/(site+'.npy'),before['files'][site+'.npy']))
        np.testing.assert_allclose(panel[:,groups['previous']],original,atol=2.e-14,rtol=0.)
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        files[path.name] = digest(path)
        row = evaluate(panel,i,names,groups,stress[site],sampled)
        results[site] = row
        print(site,{k:round(row[k]['percent'],6) for k in [*REQUIRED,'public','raw/resampling971/natural',
                  'raw/resampling971/permuted','raw/twins959/single']},pressure(),flush=True)
    table = dest/'summary.csv'
    with table.open('x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','rival','rank','count','mse','rival_mse','gain_pct',
                         'worst_omission_pct','draws','low_pct','high_pct'])
        for site,rows in results.items():
            for k,r in rows.items():
                for size in ceiling.DRAWS:
                    writer.writerow([site,k,r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*r['intervals'][size]['97.5']])
    files[table.name] = digest(table)
    record = dict(study=972,lock=lock,issue=pin,previous=previous,parents=PINS,
                  decision=decision(results),sites=results,methods=methods,files=files)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    root = Path(sys.argv[1])
    checked(prior.REPO/'docs/systems_protein_transplant_plan.md',PLAN)
    for row in (root/'program.sha256').read_text().splitlines():
        pin,name = row.split('  ')
        checked(root/'repo'/name,pin)
        checked(prior.REPO/name,pin)
    lock = digest(root/'program.sha256')
    print(issue(root,lock,sys.argv[3]) if sys.argv[2]=='issue' else score(root,lock,*sys.argv[3:]))
