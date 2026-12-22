"""1050. Transfer the published early-response timing into a signaling readout."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import hyp1f1

HOME = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
ATLAS = HOME/'2026-12-18-systems-atlas/issued/metadata.npz'
BASE = HOME/'2026-12-19-systems-pause'
PLAN = '0f01546db79c7b1e763ad8779af155d0b473d46e50447239eb7c8111db5ec6b6'
REFERENCE = 'f6631cab2ab4ca980fb814fbbee5f0edfb2c1723d7bebd411aae8a973a128d50'
PARENT = 'c51013bda8d47e07415ee50939b012d7f962b49cfc1cc1d377980dcfb822db79'
CATALOG = '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
NAMES = ['1050.'+k for k in ('erk','unit','common','shuffle','no_flag','half','double','curve','standalone')]


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(path,pin):
    if digest(path)!=pin:
        raise ValueError(f'Checksum failed for {path}')
    return path


def lock(root,kind,pin):
    if not __debug__:
        raise ValueError('Assertions required')
    check('docs/early1050_plan.md',PLAN)
    for line in check(root/f'{kind}.sha256',pin).read_text().splitlines():
        h,name = line.split('  ',1)
        check(root/'repo'/name,h)
        check(name,h)


def unit(elapsed,peak,half):
    """Causal pulse and exact low-pass integral, stable even for equal rates."""
    t = np.maximum(0.,elapsed)
    a,b = 2/peak,np.log(2.)/half
    response = (t/peak)**2*np.exp(2.-a*t)
    # Kummer's transform keeps the hypergeometric argument nonpositive.
    diff = -abs(a-b)*t
    integral = hyp1f1(np.where(a>=b,3.,1.),4.,diff)
    protein = b*t**3/(3*peak**2)*np.exp(2.-np.minimum(a,b)*t)*integral
    return response,protein


def empirical(minutes,peak,height,half):
    def curve(t):
        return np.exp2(height*(t/peak)**2*np.exp(2.-2*t/peak))-1
    nodes,weights = np.polynomial.legendre.leggauss(128)
    t = minutes[:,None,None].astype(float)
    b = np.log(2.)/half
    s = t*(1.+nodes[:,None])/2.
    integral = t[:,0]*b/2.*np.einsum('tng,n->tg',np.exp(-b*(t-s))*curve(s),weights)
    return curve(t[:,0]),integral


def driven(minutes,activity,peak,height,half):
    elapsed = minutes[:,None]-(minutes[1:]+minutes[:-1])/2.
    r,p = unit(elapsed[:,:,None],peak,half)
    weight = np.maximum(0.,np.diff(activity))
    return tuple(np.einsum('tng,n->tg',v,weight)*(np.exp2(height)-1.) for v in (r,p))


def prior(root,meta):
    with check(root/'public/direct.csv',REFERENCE).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==399 and len({r['dataset'] for r in rows})==8
    ids,features = [],[]
    for i,ident in enumerate(meta['ensembl']):
        matched = [r for r in rows if r['ensid']==ident]
        if not matched:
            continue
        studies = {r['dataset'] for r in matched}
        flags = {r['is_IEG'] for r in matched}
        assert len(studies)>=7 and len(flags)==1 and flags<={'TRUE','FALSE'}
        contexts = [np.median([[float(r['tp']),np.log2(1.+float(r['FC_expression1']))]
                               for r in matched if r['dataset']==s],axis=0) for s in sorted(studies)]
        peak,size = np.median(contexts,axis=0)
        ids.append(i)
        features.append([peak,size,int('TRUE' in flags)])
    assert len(ids)==39 and meta['modeled'][ids].sum()==32
    return np.array(ids),np.asarray(features).T


def background():
    parent = json.loads(check(BASE/'issued.json',PARENT).read_bytes())
    path = check(BASE/'issued/coupled.npz',parent['files']['coupled.npz'])
    with np.load(path) as old:
        nodes = list(old['nodes'])
        erk = old['activity'][:,[nodes.index(k) for k in ('MAPK1','MAPK3')]].mean(1)
        return old['genes'],old['minutes'],erk,np.stack([old['rna'],old['protein']])


def forecasts(minutes,erk,params,half,base):
    peak,size,flag = params
    height = np.minimum(3.,size*np.where(flag,.30,.055))
    order = np.random.default_rng(1050).permutation(len(peak))
    main = np.stack(driven(minutes,erk,peak,height,half))
    impulse = np.stack(unit(minutes[:,None],peak,half))*(np.exp2(height)-1.)
    common = driven(minutes,erk,np.full_like(peak,np.median(peak)),height,half)
    shuffled = driven(minutes,erk,peak[order],height[order],half)
    no_flag = driven(minutes,erk,peak,np.minimum(3.,.055*size),half)
    curve = np.stack(empirical(minutes,peak,height,half))
    changes = np.stack([main,impulse,common,shuffled,no_flag,main/2,main*2,curve])
    assert np.isfinite(changes).all() and changes.min()>=0.
    updated = np.log2(np.exp2(base)+changes)
    return np.concatenate([updated,np.log2(1.+curve)[None]])


def run(root,pin):
    lock(root,'issue',pin)
    genes,t,erk,base = background()
    with np.load(check(ATLAS,CATALOG)) as meta:
        np.testing.assert_array_equal(meta['genes'],genes)
        ids,params = prior(root,meta)
        half = meta['protein_half_min'][ids]
        half = np.where(np.isnan(half),1440.,half)
    assert np.all(half>0.) and np.all(params[:2]>0.)
    # Only the 39 changed coordinates are stored. The final control has zero background.
    y = forecasts(t,erk,params,half,base[:,:,ids])
    assert y.shape==(9,2,16,39) and np.isfinite(y).all() and np.max(np.abs(y[:,:,0]))<1.e-13
    out = root/'predictions.npz'
    with out.open('xb') as f:
        np.savez(f,index=ids,genes=genes[ids],params=params,half=half,erk=erk,minutes=t,pred=y)
    note = dict(study=1050,lock=pin,plan=PLAN,reference=REFERENCE,atlas=CATALOG,parent=PARENT,
                genes=genes[ids].tolist(),models=NAMES,forecast=digest(out))
    with (root/'issued.json').open('x') as f:
        json.dump(note,f,indent=2)
    print(digest(root/'issued.json'))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
