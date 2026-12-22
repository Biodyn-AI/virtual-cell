"""973. Extend the entire 972 field, preserving the original paired schedule."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_crossfit as m
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base,ceiling = m.source,m.prior,m.base,m.previous.ceiling
PARENT = prior.BASE/'2026-12-19-systems-protein-transplant'
PREVIOUS = '57bcc2f741e38b6885064f90e06a50bfd212bee833ead201c9a3d0ba20b89927'
ISSUE = '10a68d50d9a4a9e5a3a83aa9e0afe86173fb92cf2d294a9348b730f881ec9870'
INDEX = 293
FIXED = ['adaptive_joint','repeat960','population965','gradient970','transplant972',
         *m.previous.RAW[-3:],'mixtures964/shift','twins959/single',*m.NAMES[1:]]


def join(root,lock,masked,pins):
    sites = source.site_map()
    note = read(checked(root/'masked'/'issued.json',masked))
    check(note['lock']==lock and note['source']==m.NETWORK,'Mask manifest')
    for file,pin in note['files'].items():
        checked(root/'masked'/file,pin)
    for i,(pair,pin) in enumerate(zip(base.PAIRS,pins,strict=True)):
        path = root/str(i)
        r = read(checked(path/'issued.json',pin))
        check(r['lock']==lock and r['masked']==masked and r['study']==973 and r['names']==m.NAMES,
              'Prediction manifest')
        check(r['source']==source.PINS[i] and r['pair']==list(pair) and set(r['allowed'])==set(sites)-set(pair),
              'Training split')
        wanted = {k+'.npz' for s in pair for k in sites[s]}
        check(set(r['files'])==wanted|{'fit.npz'},'Roster')
        for name,value in r['files'].items():
            checked(path/name,value)
    return dict(study=973,lock=lock,masked=masked,pairs=list(pins),parent=ISSUE,
                names=m.NAMES,sites=list(sites),cells=107323)


def fields(methods):
    labels,spec = prior.model.field(methods)
    i,j = spec[:,:2].astype(int).T
    public = np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k = np.arange(len(labels))
    check(methods[INDEX:]==m.NAMES and (j<INDEX).sum()==128627 and len(labels)==137562,'Field')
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
    # Previous is a subset of eligible, which is a subset of full.
    cache = {'previous': assess(groups['previous'])}
    for key,smaller in [('eligible','previous'),('full','eligible')]:
        p = cache[smaller]
        b,o,r = assess(np.setdiff1d(groups[key],groups[smaller]))
        cache[key] = min(p[0],b),np.minimum(p[1],o),{k:np.minimum(p[2][k],v) for k,v in r.items()}
    rows = {k:contrast(INDEX,ids,cache[k] if k in cache else assess(ids)) for k,ids in groups.items()}
    for k in FIXED:
        rows[k] = base.fixed(panel[:,INDEX],panel[:,labels.index(k)],k,plan)
    path = ceiling.ROOT/'analysis'/(prior.SITES[site_id]+'.npz')
    with np.load(checked(path,historical['file'])) as f:
        draws = {d:f[str(d)] for d in ceiling.DRAWS}
    rows['historical'] = base.contrast(panel[:,INDEX],historical['winner'],None,236215,
                       historical['best'],historical['omitted'],draws,plan)
    for k in m.NAMES:
        rows['previous/'+k] = contrast(labels.index(k),groups['previous'],cache['previous'])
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
    return dict(**verdict(m.REQUIRED[:2]),attribution=verdict(m.REQUIRED))


def layers(root,issued,i):
    old = source.old
    folders = [base.ROOT,old.old.ROOT,old.source.states.ROOT,old.ROOT,m.previous.gradient.PARENT,m.previous.PARENT]
    pins = [old.old.ISSUED,old.source.states.ISSUED,old.source.PINS,source.PINS,
            m.previous.gradient.PINS,m.previous.PINS]
    locations = [(p/str(i),r[i]) for p,r in zip(folders,pins,strict=True)]
    locations += [(PARENT,ISSUE),(root/str(i),issued['pairs'][i])]
    return [(path,read(checked(path/'issued.json',sha))) for path,sha in locations]


def score(root,lock,pin):
    issued = read(checked(root/'issued.json',pin))
    check(join(root,lock,issued['masked'],issued['pairs'])==issued,'Joint manifest')
    before = json.loads(gzip.decompress(checked(PARENT/'scores/summary.json.gz',PREVIOUS).read_bytes()))
    check(before['study']==972 and before['issue']==ISSUE,'Previous study')
    methods = before['methods']+m.NAMES
    names,spec,groups = fields(methods)
    sampled = prior.load_module(source.old.ROOT/'fast.py',prior.FAST).sampled
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',base.EARLIER)) as f:
        stress = json.load(f)['sites']
    reader = base.reader()
    dest = root/'scores'
    dest.mkdir()
    results,files,markers = {},{},{}
    for i,(site,people) in enumerate(source.site_map().items()):
        paths = layers(root,issued,i//2)
        panel = np.empty((len(people),len(names)))
        contributions = np.zeros((6,len(names)))
        for j,(key,ref) in enumerate(people.items()):
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),ref)) as packet:
                ids = packet['ids']
            parts = []
            for folder,receipt in paths:
                name = key+'.npz'
                with np.load(checked(folder/name,receipt['files'][name])) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    parts.append(f['pred'])
            truth = base.targets(reader,prior.SITES,site,key)
            losses = prior.model.losses(np.concatenate(parts),truth,spec)
            panel[j] = losses.mean(0)
            contributions += (losses-losses[:,INDEX,None])/len(people)
        original = np.load(checked(PARENT/'scores'/(site+'.npy'),before['files'][site+'.npy']))
        np.testing.assert_allclose(panel[:,groups['previous']],original,atol=2.e-14,rtol=0.)
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        files[path.name] = digest(path)
        row = evaluate(panel,i,names,groups,stress[site],sampled)
        results[site] = row
        markers[site] = {k:contributions[:,names.index(row[k]['winner'])].tolist()
                         for k in ['previous','adaptive_joint',m.NAMES[4]]}
        for k,values in markers[site].items():
            check(abs(np.mean(values)-row[k]['gain'])<1.e-13,'Marker decomposition')
        print(site,{k:round(row[k]['percent'],6) for k in [*m.REQUIRED,'public']},flush=True)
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
    record = dict(study=973,lock=lock,issue=pin,previous=PREVIOUS,markers=markers,
                  decision=decision(results),sites=results,methods=methods,files=files)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    root = Path(sys.argv[1])
    lock = m.program(root)
    if sys.argv[2]=='join':
        print(write(root/'issued.json',join(root,lock,sys.argv[3],sys.argv[4:])))
    else:
        check(sys.argv[2]=='score','Operation')
        print(score(root,lock,sys.argv[3]))
