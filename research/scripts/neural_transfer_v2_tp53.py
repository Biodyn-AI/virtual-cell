"""Build and validate bulk TP53 transfer in four neural systems."""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
import tarfile
import numpy as np
from scipy.stats import spearmanr
from neural_transfer_v2 import signed_edges,edge_records,lad_gain
from ucla_npc_score import digest


def transfer(a,b,edges):
    aa,bb=a.mean(axis=0),b.mean(axis=0)
    common=np.where(aa*bb>0,np.sign(aa)*np.minimum(abs(aa),abs(bb)),0.)
    keep=((a*np.sign(aa)>0).mean(0)>=2/3)&((b*np.sign(bb)>0).mean(0)>=2/3)
    half=.5*common*keep
    mix=(aa+bb)/2
    return dict(consensus_regulon=half*(1+(half*edges>0)),zero=0.*common,
                ucla_crispri=aa,h9_knockout=bb,donor_mean=mix,donor_mean_half=.5*mix,
                donor_mean_sixteenth=mix/16,concordant_minimum=common,
                reproducible_half=half,cross_calibrated_mean=(lad_gain(aa,bb)*aa+lad_gain(bb,aa)*bb)/2)


def get_ucla(raw):
    with tarfile.open(raw) as archive:
        info=json.load(archive.extractfile('manifest.json'));genes=info['genes']
        paired=[];controls=[]
        for r in range(1,7):
            vals=[]
            for t in ('control','TP53'):
                with np.load(io.BytesIO(archive.extractfile(f'REP{r}/{t}.npz').read())) as d:
                    x=np.bincount(d['i'],weights=d['x'],minlength=len(genes))
                    if x.sum()!=sum(d['depth']):raise ValueError('Pseudobulk total differs from full count depth')
                vals.append(1.e6*x/x.sum())
            paired.append(np.log2(1+vals[1])-np.log2(1+vals[0]));controls.append(vals[0])
    return genes,np.array(paired),np.mean(controls,axis=0)


def get_h9(raw):
    with gzip.open(raw,'rt') as f:
        rows=csv.reader(f,delimiter='\t');labels=next(rows)[1:]
        genes=[];values=[]
        for r in rows:
            genes.append(r[0].strip());values.append([int(z) for z in r[1:]])
    x=np.array(values,dtype=float)
    if np.any(x<0):raise ValueError('Negative counts')
    cpm=1.e6*x/x.sum(0);log=np.log2(1+cpm)
    pairs=[];c=[]
    for i in [1,2]:
        cols=[labels.index(f'{line}_NPC_rep{i}') for line in ['H9WT','LCWT']]
        c.extend(cols)
        for line in ['H9TP53KOC1','H9TP53KOC2','H9TP53KO']:
            pairs.append(log[:,labels.index(f'{line}_NPC_rep{i}')]-log[:,cols].mean(1))
    return genes,np.stack(pairs),cpm[:,c].mean(1)


def freeze(ucla,h9,edges,output):
    ag,a,ac=get_ucla(ucla);bg,b,bc=get_h9(h9)
    au,bu=Counter(ag),Counter(bg);ai={g:i for i,g in enumerate(ag)};bi={g:i for i,g in enumerate(bg)}
    genes=[g for g in ag if g!='TP53' and au[g]==bu[g]==1 and ac[ai[g]]>=1 and bc[bi[g]]>=1]
    a=a[:,[ai[g] for g in genes]];b=b[:,[bi[g] for g in genes]]
    direction=signed_edges(edge_records(edges),['TP53'],genes)[0]
    predicted=transfer(a,b,direction)
    np.savez_compressed(output,genes=np.array(genes),methods=np.array(list(predicted)),
                        predictions=np.array(list(predicted.values())))
    return {'genes':len(genes),'forecast_sha256':digest(output),'input_sha256':{p.name:digest(p) for p in (ucla,h9,edges)},
            'nonzero':{k:int(np.count_nonzero(v)) for k,v in predicted.items()}}


def evaluate(genes, effects, names, pred):
    # Input sample contrasts are indexed by the author's repeat labels; the unpaired
    # primary difference of arm means equals the mean of these numbered contrasts.
    obs=effects.mean(0)
    methods={}
    for i,name in enumerate(names):
        x=pred[i]
        r=float(spearmanr(x,obs).statistic) if np.std(x)>0 else 0.
        methods[name]=dict(mae=float(abs(x-obs).mean()),spearman=r,
                           replicate_mae=[float(abs(x-y).mean()) for y in effects])
    prim=names.index('consensus_regulon')
    other=[i for i in range(len(names)) if i!=prim]
    best=min(other,key=lambda i:methods[names[i]]['mae'])
    gains=abs(pred[best]-obs)-abs(pred[prim]-obs)
    rng=np.random.default_rng(116970)
    # Generate small batches to keep peak storage independent of bootstrap count.
    boot=np.concatenate([gains[rng.integers(len(genes),size=(50,len(genes)))].mean(1) for _ in range(40)])
    return dict(genes=len(genes),methods=methods,best_mae_referent=names[best],
                primary_gain=float(gains.mean()),gain_95=np.quantile(boot,[.025,.975]).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ucla','h9','edges','output'):
        p.add_argument(k,type=Path)
    args=vars(p.parse_args());detail=freeze(**args)
    args['output'].with_suffix('.json').write_text(json.dumps(detail,indent=2)+'\n')
