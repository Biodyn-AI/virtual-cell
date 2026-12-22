"""Study 806. Conditional adjustment, eight fixed comparators and nested rival fields."""
import gzip
import json
from hashlib import file_digest
import sys

import numpy as np

from scripts import systems_redistribution_components as old
from scripts.systems_serum_reader import BASE, REPO, receipt, require, safe
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import draws_for, summary


PLAN='docs/systems_redistribution_contest_plan.md'
PLAN_PIN='17fb0c94f0b0f6e46662d2875e9cd07f69a64d8eda4ce22a8bbcd068ab1b97d6'
ROOT=BASE/'2026-12-18-systems-redistribution-contest'
ISSUE=BASE/'2026-12-18-systems-redistribution-gate/predictions'
HISTORY='3b46d9b4a06df283469e757c1aba61f8badb21328021ee49e8cc35e5f371bc40'
TRIPLES=['equal_thirds','swap_regional','swap_convex']
EXTRA=['conditional_adjustment','constant_adjustment','no_rotation_adjustment','four_adjustment',
       'regional_adjustment','three_convex','four_convex','three_calibrated']
NOM=EXTRA[0]
ANCHOR=old.ANCHOR
CANDIDATES=EXTRA+[ANCHOR]
FIELDS=('original','previous','unrestricted')
PANELS={tag+'_'+site+'_'+suffix:(tag,site+'_'+suffix,q)
        for suffix,q in [('primary',.1),('sensitivity',1.)]
        for tag,sites in old.SITES.items() for site in sites}


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def write(path,doc):
    with path.open('x') as out:
        print(json.dumps(doc,allow_nan=False),file=out)
    return sha(path)


def roster(methods,cuts=(185,188)):
    names,spec=build_field(methods)
    # Pairs from different generations interleave in the expanded ordering.
    generation=np.searchsorted(cuts,[max(a,b) for a,b,w in spec],side='right')
    bands=[np.flatnonzero(generation==j) for j in range(3)]
    return names,spec,bands


def rotation_sums(y,p,chrom,spec,bands,include,previous=None):
    """Reuse complete earlier chromosome sums and evaluate only the requested bands."""
    order=np.unique(chrom).tolist()
    ids=np.sort(np.concatenate([bands[j] for j in include]))
    selected=[spec[j] for j in ids]
    require(y.shape==p.shape[1:]==(len(chrom),y.shape[1]) and np.isfinite(y).all()
            and np.isfinite(p).all(),'Incomplete target or prediction')
    x=np.empty((y.shape[1],len(order),len(ids) if previous is None else len(spec)))
    if previous is not None:
        left=np.setdiff1d(np.arange(len(spec)),ids)
        require(previous.shape==(*x.shape[:2],len(left)),'Wrong prior loss shape')
        x[:,:,left]=previous
    for j in range(y.shape[1]):
        old.normal()
        block,_=losses(y[:,j:j+1],p[:,:,j:j+1],chrom,order,selected)
        if previous is None:
            x[j]=block
        else:
            x[j][:,ids]=block
    return x


def loss_packet(v,order,n):
    sums=v.mean(0)
    splits=v.sum(1)/n.sum()
    dropped=np.stack([np.delete(splits,j,axis=0).mean(0) for j in range(len(splits))])
    omissions=np.stack([np.delete(sums,j,axis=0).sum(0)/(n.sum()-n[j]) for j in range(len(n))])
    return dict(chromosomes=order,counts=n,rotation_sums=v,sums=sums,points=sums.sum(0)/n.sum(),
                rotation_points=splits,drop_rotation=dropped,omissions=omissions)


def check_previous(previous,v,indices,n):
    current=loss_packet(v[:,:,indices],previous['chromosomes'],n)
    for k in ('sums','rotation_points','points','omissions'):
        np.testing.assert_allclose(current[k],previous[k],rtol=0.,atol=1.e-9 if k=='sums' else 1.e-12)


def standard(key,settings):
    tag,panel,q=PANELS[key]
    folder=panel if tag=='drug' else tag+'/'+panel
    source,_,issue,_,_=settings
    file=folder+'/forecasts.npz'
    with np.load(old.checked(source/file,issue['files'][file])) as submitted:
        packet=dict(submitted)
    np.testing.assert_array_equal(packet['labels'],issue['methods'])
    raw_root=BASE/('2026-12-18-systems-'+(tag+'-frozen-data' if tag!='drug' else 'redistribution-acquisition/issued'))
    raw_meta=receipt(raw_root/'issued.json',old.ACQUISITIONS[tag])
    name=panel.split('_')[0]+'.npz'
    with np.load(old.checked(raw_root/name,raw_meta['files'][name])) as raw:
        np.testing.assert_array_equal(packet['common'],raw['common'])
        y=old.targets(raw['raw'],packet['groups'],q)
    subset={k:packet['predictions'][issue['methods'].index(k)] for k in old.INPUTS}
    alternatives=old.mixtures(subset)
    p=np.concatenate([packet['predictions'],np.stack([alternatives[k] for k in TRIPLES])])
    packet.pop('predictions')
    return packet,y,p


def histories():
    earlier,later=old.sources(793),old.sources(797)
    require(earlier[-1]==later[-1] and sha(REPO/PLAN)==PLAN_PIN,'Original competition or plan changed')
    methods=earlier[2]['methods']+TRIPLES+EXTRA
    names,spec,bands=roster(methods)
    require([len(b) for b in bands]==[51245,1677,4604] and [names[j] for j in bands[0]]==earlier[-1],
            'Original methods changed')
    return dict(serum=earlier,oxygen=earlier,drug=later),methods,names,spec,bands


def check_triples(a,v,previous_labels,n):
    for k in TRIPLES:
        j=previous_labels.index(k)
        prior=a['labels'].tolist().index(k)
        np.testing.assert_allclose(v[:,:,j].mean(0),a['sums'][:,prior],rtol=0.,atol=1e-9)
        np.testing.assert_allclose(v[:,:,j].sum(1)/n.sum(),a['rotation_errors'][:,prior],rtol=0.,atol=1e-12)


def warm():
    """Only historical files are opened here. No Study 805 estimates are needed."""
    old.normal()
    settings,methods,names,spec,bands=histories()
    manifest=old.checked(old.ROOT/'SHA256SUMS',HISTORY)
    saved={v:k for k,v in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    dest=ROOT/'previous'
    dest.mkdir()
    compact=np.sort(np.concatenate(bands[:2]))
    previous_labels=[names[i] for i in compact]
    idx=np.searchsorted(compact,bands[0])
    hashes={}
    for key,(tag,panel,q) in PANELS.items():
        old.normal()
        packet,y,p=standard(key,settings[tag])
        chrom=packet['chromosome']
        order,n=np.unique(chrom,return_counts=True)
        v=rotation_sums(y,p,chrom,spec,bands,[0,1])
        old_order,old_n,sums,splits,_,_,_=old.load(tag,panel,settings[tag],q)
        np.testing.assert_array_equal(order,old_order)
        np.testing.assert_array_equal(n,old_n)
        original=dict(sums=sums,rotation_points=splits,chromosomes=order,
                      points=sums.sum(0)/n.sum(),
                      omissions=(sums.sum(0)-sums)/(n.sum()-n[:,None]))
        check_previous(original,v,idx,n)
        child='assessment/'+key+'.npz'
        with np.load(old.checked(old.ROOT/child,saved[child])) as a:
            check_triples(a,v,previous_labels,n)
        path=dest/(key+'.npz')
        with path.open('xb') as f:
            np.savez(f,rotation_sums=v,chromosomes=order,counts=n)
        hashes[key]=sha(path)
        print('Verified prior field',key,v.shape,flush=True)
        del v,p
    return write(dest/'issued.json',dict(plan=PLAN_PIN,prior=HISTORY,methods=methods[:188],files=hashes))


def rank(sums,n,weights,bands,indices):
    """Expand a nested field by taking the lower of two disjoint minima per draw."""
    running={}
    size=0
    for field,ids in zip(FIELDS,bands,strict=True):
        size+=len(ids)
        positions={int(i):j for j,i in enumerate(ids)}
        exclusions={k:positions.get(i) for k,i in indices.items()}
        # Most candidates are absent from this band. Share that minimum.
        selected=old.best(sums[:,ids],n,weights,{v:v for v in set(exclusions.values())})
        for k,skip in exclusions.items():
            value,which=selected[skip]
            winner=ids[which]
            if k in running:
                earlier,first=running[k]
                choose=(earlier<value)|((earlier==value)&(first<winner))
                value=np.where(choose,earlier,value)
                winner=np.where(choose,first,winner)
            running[k]=value,winner
            yield k,field,size,value,winner


def compare(sums,n,names,bands,candidates,draws,single=False):
    weights=draws_for(len(n),draws,689)
    points={k:names.index(k) for k in candidates}
    selected={k:weights@sums[:,i]/(weights@n) for k,i in points.items()}
    active=candidates[:1] if single else candidates
    output={k:{v:summary(k,v,v,1,selected[k],selected[v],draws)
               for v in candidates if v!=k} for k in active}
    if single:
        k=active[0]
        values=old.best(sums,n,weights,{k:points[k]})[k]
        searches=[(k,'unrestricted',len(names),*values)]
    else:
        searches=rank(sums,n,weights,bands,points)
    # Check every winner on the complete panel and omissions against all rivals.
    width=len(n)+1
    table=weights[:width]@sums/(weights[:width]@n)[:,None]
    ids={field:np.sort(np.concatenate(bands[:j+1])) for j,field in enumerate(FIELDS)}
    for k,field,size,loss,winners in searches:
        rivals=ids[field]
        rivals=rivals[rivals!=points[k]]
        require(len(rivals) in (size,size-1),'Changed field')
        direct=rivals[table[:,rivals].argmin(1)]
        np.testing.assert_allclose(loss[:width],table[np.arange(width),direct],atol=2e-13,rtol=0.)
        row=summary(k,field,names[direct[0]],len(rivals),selected[k],loss,draws)
        row['omit_winner']=[names[i] for i in direct[1:]]
        output[k][field]=row
    return output


def extend(first):
    return any(rows['unrestricted']['gain']>0 for rows in first.values())


def judge(runs):
    require(list(runs)==(['16384','65536'] if extend(runs['16384']) else ['16384']),
            'Unscheduled repeat or missing run')
    def passed(model,k,level):
        rows=[run[model][k] for run in runs.values()]
        return all(min(r['gain'],r['lower_'+level],*r['omissions'])>0 for r in rows)
    return {level:{model:{k:passed(model,k,level) for k in rows}
                   for model,rows in runs['16384'].items()} for level in ('97_5','98_75')}


def contest(x,n,names,bands,single=False):
    candidates=[NOM,ANCHOR] if single else CANDIDATES
    runs={}
    for draws in (16384,65536):
        old.normal()
        runs[str(draws)]=compare(x,n,names,bands,candidates,draws,single)
        if not extend(runs[str(draws)]):
            break
    return dict(runs=runs,decisions=judge(runs))


def authenticate(root,note,identity,keys):
    require(set(note['panels'])==set(keys) and note==dict(identity,panels=note['panels'],files=note['files']),
            'Different join procedure')
    files={}
    for key,pin in note['panels'].items():
        folder=root/key
        item=receipt(folder/'issued.json',pin)
        require(item==dict(identity,key=key,files=item['files']) and 'forecasts.npz' in item['files'],
                'Unexpected forecast receipt')
        files[key+'/issued.json']=pin
        for member,digest in item['files'].items():
            old.checked(safe(folder,member),digest)
            files[key+'/'+member]=digest
    require(files==note['files'],'Changed release content')


def validate(current,previous,shape):
    for k in ('common','chromosome','groups'):
        np.testing.assert_array_equal(current[k],previous[k])
    np.testing.assert_array_equal(current['labels'],EXTRA)
    p=current['predictions']
    require(p.shape==(len(EXTRA),*shape) and np.isfinite(p).all(),'Invalid candidate estimates')
    return p


def rotation_indices(count):
    return {role+str(j+1):tuple(i for i in range(count) if (role=='single')==(i==j))
            for j in range(count) for role in ('single','drop')}


def joined(pin):
    note=receipt(ISSUE/'issued.json',pin)
    program=receipt(ISSUE.parent/'program.json',note['program'])
    for file,value in program.items():
        old.checked(safe(REPO,file),value)
    plan='eec6ec81431d9692d40fdbd0e00b3fee4fbfb310c84c47301d228851391130be'
    old.checked(REPO/'docs/repeat_systems_redistribution_gate_plan.md',plan)
    prior=receipt(BASE/'2026-12-18-systems-redistribution-nested/fits/issued.json',note['prior'])
    require(prior['study']==804 and set(prior['panels'])==set(PANELS),'Inconsistent nested fits')
    identity=dict(study=805,methods=EXTRA,prior=note['prior'],plan=plan,program=note['program'],
                  sources=dict(drug=old.ISSUES[797],earlier=old.ISSUES[793]))
    authenticate(ISSUE,note,identity,PANELS)
    return note


def expand(key,settings,spec,bands,prepared,issue,dest):
    stock,y,p=standard(key,settings)
    member=key+'/forecasts.npz'
    with np.load(old.checked(ISSUE/member,issue['files'][member])) as bank:
        candidates=validate(bank,stock,y.shape)
    raw=np.concatenate([p,candidates])
    chrom=stock['chromosome']
    order,n=np.unique(chrom,return_counts=True)
    file=ROOT/'previous'/(key+'.npz')
    with np.load(old.checked(file,prepared['files'][key])) as packet:
        np.testing.assert_array_equal(n,packet['counts'])
        np.testing.assert_array_equal(order,packet['chromosomes'])
        v=rotation_sums(y,raw,chrom,spec,bands,[2],packet['rotation_sums'])
    packet=loss_packet(v,order,n)
    np.testing.assert_allclose(packet['rotation_points'][:,:len(raw)],np.abs(raw-y).mean(1).T,
                               atol=2.e-12,rtol=0.)
    with (dest/(key+'.npz')).open('xb') as f:
        np.savez_compressed(f,**packet)
    return v,n,order


def assess(pin,warm_pin):
    old.normal()
    settings,methods,names,spec,bands=histories()
    prepared=receipt(ROOT/'previous/issued.json',warm_pin)
    require(prepared['plan']==PLAN_PIN and prepared['methods']==methods[:188]
            and prepared['prior']==HISTORY and set(prepared['files'])==set(PANELS),'Changed prior field')
    issue=joined(pin)
    dest=ROOT/'scores'
    dest.mkdir()
    panels={}
    for key,(tag,_,q) in PANELS.items():
        old.normal()
        v,n,order=expand(key,settings[tag],spec,bands,prepared,issue,dest)
        pooled=contest(v.mean(0),n,names,bands)
        first=pooled['runs']['16384'][NOM]
        print(key,{k:round(first[k]['gain_pct'],6) for k in (ANCHOR,*FIELDS)},
              first['unrestricted']['winner'],flush=True)
        cache={}
        rotations={}
        for rotation,indices in rotation_indices(len(v)).items():
            if indices not in cache:
                x=v[list(indices)].mean(0)
                cache[indices]=contest(x,n,names,bands,True)
            rotations[rotation]=cache[indices]
        panels[key]=dict(q=q,genes=int(n.sum()),chromosomes=order.tolist(),all=pooled,
                         rotations=rotations,totals=sha(dest/(key+'.npz')))
        write(dest/(key+'.json'),panels[key])
        del v
    require(sha(ISSUE/'issued.json')==pin,'Join changed during evaluation')
    report=dict(study=806,plan=PLAN_PIN,forecast=pin,prior=warm_pin,anchor=ANCHOR,
                nominee=NOM,methods=methods,names=names,candidates=CANDIDATES,seed=689,panels=panels)
    path=dest/'comparisons.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    return sha(path)


if __name__=='__main__':
    print(warm() if sys.argv[1:] == ['prepare'] else assess(*sys.argv[1:]))
