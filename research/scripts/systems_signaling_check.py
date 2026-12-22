"""Issue and test historical human MCF10A phosphosite activity proxies, study 648."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from itertools import permutations
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.systems_signaling_check_metadata import GROSS, GROSS_PIN, download, labels

PLAN='f607fed5905b0924a26c881726f6bed882bec2025f63f3d87080cbbefac1b4b2'
ANNOTATION='8246fb3191b93d8604eb41cbd04e8dfd0c0bf3ac1a19f40fb52f5375dd508589'
METADATA='3f067ae4bdc7b771966edac9e6a7595ad41058295084462bb5c6c65be1180cca'
ISSUED={'625':'bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3',
        '637':'331fbe8153347cad42451f757f3c8366e65e935d5d5405d5dfd605749637b37a'}
METHODS=('637.full','625.full','637.no_chromatin','637.no_stability','637.no_adaptation','637.no_feedback')
HOURS=(1,4,8,24,48)
MINUTE=tuple(t*60 for t in HOURS)
CLAMPS={'MAPK1','MAPK3','AKT1','AKT2'}


class Channel(NamedTuple):
    gene:str
    marker:str
    site:str
    sign:int
    total:str=''


SITES=(Channel('CHEK1','Chk1_pS296','S296',1,'Chk1'),Channel('JUN','c-Jun_pS73','S73',1),
       Channel('RAF1','C-Raf_pS338','S338',1,'C-Raf'),Channel('GYS1','Gys_pS641','S641',-1,'Gys'),
       Channel('PDPK1','PDK1_pS241','S241',1,'PDK1'),Channel('TSC2','Tuberin_pT1462','T1462',-1,'Tuberin'),
       Channel('CDK1','Cdc2_pY15','Y15',-1,'CDK1'),Channel('ELK1','Elk1_pS383','S383',1),
       Channel('STAT3','Stat3_pY705','Y705',1,'Stat3'),Channel('MET','P-Met_pY1234_Y1235','Y1234|Y1235',1))
GENES=[s.gene for s in SITES]
PANELS=dict(core=GENES[:6],expanded=GENES[:8],exposed=GENES[8:],all=GENES)
REPO=Path(__file__).resolve().parents[1]


def verified(path,pin):
    content=path.read_bytes()
    if sha256(content).hexdigest()!=pin:
        raise ValueError(f'Bad source digest for {path.name}')
    return content


def save(path,record):
    raw=json.dumps(record,indent=2,allow_nan=False).encode()
    with path.open('xb') as out:
        out.write(raw)
    print(path.name,sha256(raw).hexdigest(),flush=True)


def validate_marker(row,channel):
    tag='C' if channel.gene in ('CDK1','ELK1') else 'V'
    sign='a' if channel.sign==1 else 'i'
    if channel.gene in ('ELK1','MET'):
        sign='NA'
    if (row['MDD_style'].replace('\\_','_')!=channel.marker or row['MDD']!=channel.marker+'-R-'+tag
            or row['Symbols']!=channel.gene or row['Sites']!=channel.site or row['Effect']!=sign
            or channel.gene in CLAMPS):
        raise ValueError('Unapproved site, antibody, effect or gene')


def dictionary(root):
    metadata=json.loads(verified(root/'metadata.json',METADATA))['gross']
    entries=list(csv.DictReader(StringIO(verified(root/'annotations.csv',ANNOTATION).decode())))
    index={r['MDD_style'].replace('\\_','_'):r for r in entries}
    antigens=metadata['antibodies']
    if (len(index)!=len(entries) or len(antigens)!=len(set(antigens)) or set(antigens)-set(index)!={'Myosin-IIa_pS1943'}
            or metadata['sha256']!=GROSS_PIN or len(set(GENES))!=len(GENES)):
        raise ValueError('Different RPPA dictionary')
    for s in SITES:
        validate_marker(index[s.marker],s)
        if s.total:
            total=index[s.total]
            if total['Symbols']!=('CDC2' if s.gene=='CDK1' else s.gene) or total['Sites']!='NA':
                raise ValueError('Incompatible same-gene total')
    selected={s.marker:s.gene for s in SITES}
    flags={}
    for name in antigens:
        if '_p' not in name:
            continue
        row=index.get(name)
        if not row:
            reason='dictionary spelling'
        elif set(row['Symbols'].split()) & CLAMPS:
            reason='imposed pool'
        elif len(row['Symbols'].split())!=1:
            reason='multiple symbols'
        elif name in selected:
            gene=selected[name]
            reason='core' if gene in PANELS['core'] else 'prior overlap' if gene in PANELS['exposed'] else 'additional'
        elif name=='YAP_pS127':
            reason='conflicting orientation'
        elif '|' in row['Sites'] or row['Sites']=='NA':
            reason='multiple positions or unspecified'
        else:
            reason='outside signed whitelist'
        flags[name]=reason
    return flags


def select(nodes,times,activity):
    if (len(nodes)!=len(set(nodes)) or len(times)!=len(set(times)) or activity.shape!=(len(times),len(nodes))
            or not set(GENES)<=set(nodes) or not set(MINUTE)<=set(times) or not np.isfinite(activity).all()
            or np.max(abs(activity))>1+1e-12):
        raise ValueError('Invalid activity or axes')
    where=[list(nodes).index(g) for g in GENES]
    slots=[list(times).index(t) for t in MINUTE]
    return activity[np.ix_(slots,where)].T


def issue(root):
    flags=dictionary(root)
    folders={'625':'proteostasis','637':'promoters'}
    sources={}
    forecasts={}
    for method in METHODS:
        family,variant=method.split('.')
        base=root.parent/('2026-12-18-systems-'+folders[family])/'issued'
        info=json.loads(verified(base/'issued.json',ISSUED[family]))
        key=variant+'.npz'
        sources[method]=info['files'][key]
        with np.load(BytesIO(verified(base/key,sources[method]))) as f:
            if len(f['nodes'])!=6543 or len(f['minutes'])!=16:
                raise ValueError('Wrong signaling model')
            if method==METHODS[0]:
                nodes,times=f['nodes'],f['minutes']
            np.testing.assert_array_equal(nodes,f['nodes'])
            np.testing.assert_array_equal(times,f['minutes'])
            forecasts[method]=select(nodes,times,f['activity']).tolist()
    save(root/'issued.json',dict(study=648,plan=PLAN,gross=GROSS_PIN,annotations=ANNOTATION,
         origin=ISSUED,sources=sources,minutes=MINUTE,genes=GENES,channels=[s._asdict() for s in SITES],
         flags=flags,forecasts=forecasts,program=sha256(Path(__file__).read_bytes()).hexdigest()))


def read_matrix(raw,names):
    fields,antibodies=labels(raw)
    required=[f'{arm}_{t}' for t in HOURS for arm in ('EGF','PBS')]
    if not set(required)<=set(fields) or any(antibodies.count(name)!=1 for name in names):
        raise ValueError('Missing or duplicated measurements')
    selected={}
    for name,line in zip(antibodies,raw.splitlines()[1:],strict=True):
        if name not in names:
            continue
        row=next(csv.reader([line.decode()],strict=True))
        if len(row)!=len(fields) or row[0]!=name:
            raise ValueError('Misaligned antibody')
        pairs=np.array([float(row[fields.index(k)]) for k in required]).reshape(-1,2)
        if not np.isfinite(pairs).all():
            raise ValueError('Missing observation')
        selected[name]=pairs[:,0]-pairs[:,1]
    return selected


def orient(channel,values,correct):
    if correct and not channel.total:
        raise ValueError('Cannot estimate relative phosphorylation')
    return channel.sign*(values[channel.marker]-(values[channel.total] if correct else 0.))


def ceiling(y,p):
    """The minimizer of sum |y-a*p| is a weighted median, projected onto a>=0."""
    use=p!=0
    ratios=y[use]/p[use]
    order=np.argsort(ratios)
    weight=abs(p[use][order])
    gain=max(0.,float(ratios[order[np.searchsorted(weight.cumsum(),weight.sum()/2)]])) if len(order) else 0.
    error=float(np.mean(abs(y-gain*p)))
    candidates=np.r_[0.,ratios[ratios>0]]
    direct=min(float(np.mean(abs(y-c*p))) for c in candidates)
    if abs(error-direct)>1e-12:
        raise ArithmeticError('Gain ceiling mismatch')
    return dict(gain=gain,mae=error)


def describe(p,y,contrast):
    def sign(v):
        return np.where(abs(v)<=1e-12,0.,np.sign(v))
    agreement=(1.+sign(p)*sign(y))/2.
    def subset(mask):
        return float(agreement[mask].mean()) if mask.any() else None
    substantial=abs(contrast)>=.1
    diff=p-y
    return dict(mae=float(abs(diff).mean()),bias=float(diff.mean()),rmse=float(np.sqrt((diff**2).mean())),
        correlation=float(np.corrcoef(p.ravel(),y.ravel())[0,1]) if np.ptp(p) and np.ptp(y) else None,
        direction=float(agreement.mean()),up=subset(sign(y)>0),down=subset(sign(y)<0),
        observed_up=int((sign(y)>0).sum()),observed_down=int((sign(y)<0).sum()),
        predicted_up=int((sign(p)>0).sum()),predicted_down=int((sign(p)<0).sum()),
        substantial_direction=subset(substantial),substantial_n=int(substantial.sum()))


def assignments(y,p):
    n=len(p)
    rng=np.random.default_rng(648)
    order=np.array(list(permutations(range(n)))) if n<=8 else np.array([rng.permutation(n) for _ in range(16384)])
    costs=abs(y[:,None,:]-p[None,:,:]).mean(2)
    losses=costs[np.arange(n),order].mean(1)
    actual=abs(y-p).mean()
    return dict(draws=len(order),exact=n<=8,mae=float(losses.mean()),expected=float(costs.mean()),
        tail=float((losses<=actual+1e-14).mean()),limits=np.quantile(losses,[.025,.975]).tolist())


def resampled(y,forecasts,w):
    """Whole-node weights repeat every clock and both sides of the reassignment."""
    main=forecasts[METHODS[0]]
    fixed={name:w@abs(p-y).mean(1) for name,p in forecasts.items()}
    fixed['pooled']=(w*abs((w@main)[:,None,:]-y).mean(2)).sum(1)
    fixed['field']=np.minimum.reduce([v for k,v in fixed.items() if k!=METHODS[0]])
    fixed['inverted']=w@abs(main+y).mean(1)
    distance=abs(y[:,None,:]-main[None,:,:]).mean(2)
    fixed['shuffle']=((w@distance)*w).sum(1)
    return fixed


def check_draws(y,forecasts,draws,scores):
    """Literal replicated arrays independently verify all point and deletion losses and every draw."""
    n=len(y)
    complete=np.arange(n)
    omissions=np.array([np.delete(complete,i) for i in complete])
    gap=0.
    for offset,indices in ((0,complete[None]),(1,omissions),(n+1,draws)):
        for start in range(0,len(indices),256):
            sample=indices[start:start+256]
            observed=y[sample]
            main=forecasts[METHODS[0]][sample]
            direct={k:abs(p[sample]-observed).mean((1,2)) for k,p in forecasts.items()}
            direct['pooled']=abs(main.mean(1,keepdims=True)-observed).mean((1,2))
            direct['field']=np.min(np.stack([v for k,v in direct.items() if k!=METHODS[0]]),0)
            direct['inverted']=abs(main+observed).mean((1,2))
            direct['shuffle']=abs(observed[:,:,None]-main[:,None,:]).mean((1,2,3))
            if direct.keys()!=scores.keys():
                raise ArithmeticError('Different competitors')
            for k,v in direct.items():
                reference=scores[k][start+offset:start+offset+len(sample)]
                gap=max(gap,float(abs(v-reference).max()))
    if gap>1e-12:
        raise ArithmeticError('Resampled losses changed')
    return gap


def evaluate(channels,values,bank,correct):
    genes=[s.gene for s in channels]
    loc=[GENES.index(g) for g in genes]
    contrasts=np.stack([orient(s,values,correct) for s in channels])
    if not np.isfinite(contrasts).all() or len(set(loc))!=len(loc) or len(loc)<2:
        raise ValueError('Invalid or insufficient targets')
    y=np.tanh(.5*contrasts)
    forecasts={name:bank[name][loc] for name in METHODS}
    forecasts['zero']=np.zeros_like(y)
    main=forecasts[METHODS[0]]
    n=len(y)
    draws=np.random.default_rng(648).integers(n,size=(16384,n))
    weights=np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),np.eye(n)[draws].mean(1)])
    scores=resampled(y,forecasts,weights)
    gap=check_draws(y,forecasts,draws,scores)
    fixed={**forecasts,'pooled':np.broadcast_to(main.mean(0),y.shape),'inverted':-main}
    descriptions={}
    for k,p in fixed.items():
        descriptions[k]=dict(all=describe(p,y,contrasts),
            clocks=[describe(p[:,i],y[:,i],contrasts[:,i]) for i in range(len(MINUTE))],
            nodes=[describe(a,b,c) for a,b,c in zip(p,y,contrasts,strict=True)])
    winner=min([k for k in fixed if k not in ('inverted',METHODS[0])],key=lambda k:scores[k][0])
    comparisons={}
    for k,loss in scores.items():
        if k==METHODS[0]:
            continue
        diff=loss-scores[METHODS[0]]
        limits=np.quantile(diff[n+1:],[.0125,.025,.975,.9875])
        comparisons[k]=dict(winner=winner if k=='field' else k,mae=loss[0],gain=diff[0],
            gain_pct=100*diff[0]/loss[0] if loss[0]>0 else None,
            omissions=diff[1:n+1].tolist(),lower_97_5=limits[0],lower_95=limits[1],
            upper_95=limits[2],upper_97_5=limits[3])
    return dict(genes=genes,correct_total=correct,oriented_log2=contrasts.tolist(),observed_proxy=y.tolist(),
                descriptions=descriptions,comparisons=comparisons,assignment=assignments(y,main),
                ceiling={k:ceiling(y,v) for k,v in fixed.items() if k!='inverted'},check_gap=gap)


def score(root,pin):
    issued=json.loads(verified(root/'issued.json',pin))
    if (issued['plan']!=PLAN or issued['genes']!=GENES or issued['minutes']!=list(MINUTE)
            or issued['origin']!=ISSUED or issued['flags']!=dictionary(root)
            or issued['program']!=sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Issue changed')
    bank={k:np.asarray(v) for k,v in issued['forecasts'].items()}
    if tuple(bank)!=METHODS or any(v.shape!=(10,5) or not np.isfinite(v).all() for v in bank.values()):
        raise ValueError('Invalid issued forecasts')
    # Authenticate the public matrix before decoding any of the selected measurements.
    raw=download(GROSS)
    if sha256(raw).hexdigest()!=GROSS_PIN or len(raw)!=220940:
        raise ValueError('Different historical matrix')
    observed=read_matrix(raw,{label for s in SITES for label in (s.marker,s.total) if label})
    reports={}
    for label,genes in PANELS.items():
        channels=[s for s in SITES if s.gene in genes]
        reports[label]=evaluate(channels,observed,bank,False)
        paired=[s for s in channels if s.total]
        if len(paired)>1:
            reports[label+'_matched']=evaluate(paired,observed,bank,False)
            reports[label+'_corrected']=evaluate(paired,observed,bank,True)
    save(root/'assessment.json',dict(issue=pin,source=GROSS_PIN,minutes=MINUTE,
         measured_log2={k:v.tolist() for k,v in observed.items()},reports=reports))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--score',help='Only read measurements when the prediction receipt digest is supplied.')
    args=parser.parse_args()
    verified(REPO/'docs/systems_signaling_check_plan.md',PLAN)
    verified(args.root/'plan.md',PLAN)
    if args.score:
        score(args.root,args.score)
    else:
        issue(args.root)
