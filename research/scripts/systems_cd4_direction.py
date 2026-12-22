"""918. Descriptive loss curvature on the already scored 916 forecasting paths."""
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np


BASE = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
SOURCE = BASE/'2026-12-19-systems-cd4-shared-score/scores'
DEST = BASE/'2026-12-19-systems-cd4-direction'
PIN = 'bd88fcb2c647a1247ea1bc53edc561e34173c22582e0535b66d352fce19554ae'
SITES = ['Stanford','Berlin','Miami','Melbourne','CAVA','Immuno']
ANCHOR = 'eight/transfer894'
DRAWS = 65536
WEIGHTS = (0., .25, .4, .5, .75, 1.)


def checked(name, digest):
    path = SOURCE/name
    if path.is_symlink():
        raise ValueError('Symlink')
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest()!=digest:
        raise ValueError('Changed input '+name)
    return body


def select(labels, panel, branch):
    other = 'network915/'+branch
    pair = ANCHOR+'+'+other
    fixed = 'shared916' if branch=='joint' else 'shared916/'+branch
    # Mixture prefix gives the weight of the anchor, not the network.
    names = [ANCHOR,'75:'+pair,fixed,pair,'25:'+pair,other]
    return {w:panel[:,labels.index(name)] for w,name in zip(WEIGHTS,names,strict=True)}


def curve(loss):
    c = 2*(loss[0]+loss[1])-4*loss[.5]
    g = loss[1]-loss[0]-c
    err = max(np.max(abs(loss[w]-(loss[0]+w*g+w*w*c))) for w in WEIGHTS)
    # Alternate solution from .25 and .75 without the midpoint or pure network.
    c_alt = 2*((loss[.75]-loss[0])/.75-4*(loss[.25]-loss[0]))
    g_alt = 4*(loss[.25]-loss[0])-.25*c_alt
    if (c.min() < -1.e-12 or not np.isfinite(err) or err>1.e-12 or
            np.max(abs(c-c_alt))>1.e-12 or np.max(abs(g-g_alt))>1.e-12):
        raise ValueError('Nonquadratic or misaligned participant losses')
    return g,c,err


def hindsight(anchor, g, c):
    candidates = [0.,1.]
    if c>0:
        candidates.append(float(np.clip(-g/(2*c),0,1)))
    def loss(w):
        return anchor+w*g+w*w*c
    weight = min(candidates,key=loss)
    optimum = loss(weight)
    regret = loss(.4)-optimum
    np.testing.assert_allclose(regret,(.4-weight)*(g+2*weight*c)+(.4-weight)**2*c,atol=2.e-15)
    return dict(weight=weight,mse=optimum,regret=regret)


def summary(delta, counts):
    mean = delta.mean()
    draws = (counts@delta)/len(delta)
    leave = (delta.sum()-delta)/(len(delta)-1)
    return dict(mean=mean,interval=np.quantile(draws,[1/240,239/240]).tolist(),
                signs=dict(negative=int(sum(delta<0)),positive=int(sum(delta>0)),zero=int(sum(delta==0))),
                omissions=leave.tolist(),leave_range=[leave.min(),leave.max()])


def analyze(panel, labels, full, index):
    n = len(panel)
    counts = np.random.default_rng([918,index,DRAWS]).multinomial(n,[1/n]*n,DRAWS)
    record = dict(people=n,anchor=panel[:,labels.index(ANCHOR)].mean(),rival=full['rival'],
                  rival_name=full['winner'])
    values = {}
    for branch in ('joint','separate'):
        loss = select(labels,panel,branch)
        g,c,error = curve(loss)
        path = hindsight(record['anchor'],g.mean(),c.mean())
        path['excess_over_rival'] = path['mse']-record['rival']
        values[branch] = (g,c,loss[.4])
        record[branch] = dict(levels={str(w):x.mean() for w,x in loss.items()},
                              derivative=summary(g,counts),curvature_coefficient=summary(c,counts),
                              linear=.4*g.mean(),quadratic=.16*c.mean(),
                              derivative_at_fixed=summary(g+.8*c,counts),
                              fixed_delta=summary(loss[.4]-loss[0],counts),
                              oracle=path,reconstruction_error=error)
    gj,cj,fj = values['joint']
    gs,cs,fs = values['separate']
    record['joint_minus_separate'] = dict(
        derivative=summary(gj-gs,counts),linear=.4*(gj-gs).mean(),quadratic=.16*(cj-cs).mean(),
        fixed_delta=summary(fj-fs,counts))
    np.testing.assert_allclose(fj.mean(),full['loss'],atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(fj-fs,.4*(gj-gs)+.16*(cj-cs),atol=1.e-13,rtol=0.)
    return record


def run():
    doc = json.loads(gzip.decompress(checked('comparisons.json.gz',PIN)))
    labels = doc['labels']
    if doc['study']!=916 or len(set(labels))!=len(labels) or list(doc['files'])!=SITES:
        raise ValueError('Changed 916 field')
    reports = {}
    for index,s in enumerate(SITES):
        panel = np.load(BytesIO(checked(s+'.npy',doc['files'][s])),allow_pickle=False)
        full = doc['sites'][s]['full']
        if (panel.shape!=(len(full['omissions']),len(labels)) or not np.isfinite(panel).all()
                or full['model']!='shared916' or len(panel)<2):
            raise ValueError('Invalid panel')
        reports[s] = analyze(panel,labels,full,index)
    if sum(r['people'] for r in reports.values())!=140:
        raise ValueError('Missing participants')
    report = dict(study=918,post_hoc=True,previous=PIN,inputs=doc['files'],draws=DRAWS,
                  seeds='918, site index, 65536',sites=reports,
                  interpretation='MSE differences. Negative slope improves at the anchor. '
                  'Retrospective weights give per-site bounds only. No official decisions change.')
    with (DEST/'direction.json').open('x') as out:
        print(json.dumps(report,indent=2,allow_nan=False),file=out)


if __name__=='__main__':
    run()
