"""Single-donor integration and two-site resampling on entirely artificial arrays."""
import gzip
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_expanded_check as audit
from scripts.repeat_surface_score import envelope, loss_table


def test_blocked_scores_against_every_direct_cdf_mixture():
    grid = np.array([0,2,7,30])
    y = np.array([[30,7],[0,2],[5,33]]*20)
    rng = np.random.default_rng(1284)
    cdf = np.sort(rng.random((5,len(y),2,3)),axis=-1).astype('float32')
    names = ['a','b','c','d','consensus']
    weights = {'a+c':0.,'b+d':.77,'c+d':1.}
    labels,matrix = audit.mixtures(names,weights)
    assert labels==['a','b','c','d','a+b','a+c','a+d','b+c','b+d','c+d',
                    'uk:a+c','uk:b+d','uk:c+d','consensus']
    truth = y[...,None]<=grid[:-1]
    a,b,c,d,nominee = cdf.astype(float)
    explicit = [a,b,c,d,(a+b)/2,(a+c)/2,(a+d)/2,(b+c)/2,(b+d)/2,(c+d)/2,
                a,.23*b+.77*d,d,nominee]
    expected = [np.mean((f-truth)**2@np.diff(np.log1p(grid))) for f in explicit]
    np.testing.assert_allclose(audit.integrate(cdf,y,matrix,grid),expected,atol=2e-14,rtol=0.)
    with pytest.raises(ValueError):
        audit.mixtures(names,{'a+consensus':.2})
    with pytest.raises(ValueError):
        audit.mixtures(names,{'a+b':1.1})


def test_synthetic_two_site_replay_rejects_mismatches(tmp_path,monkeypatch):
    sizes = {'NIH':3,'Xvir':4}
    n,draws = 2,64
    monkeypatch.setattr(audit,'SIZES',sizes)
    monkeypatch.setattr(audit,'CELLS',n)
    monkeypatch.setattr(audit,'DRAWS',draws)
    rng = np.random.default_rng(42)
    names = [f'm{i}' for i in range(105)]+['consensus']
    weights = {'+'.join(pair):float(rng.random()) for pair in list(combinations(names[:97],2))[:-1]}
    spec = tmp_path/'weights.json'
    spec.write_text(json.dumps(dict(singles=names[:97],second_weight=weights)))
    digest = sha256(spec.read_bytes()).hexdigest()
    monkeypatch.setattr(audit,'WEIGHT_HASH',digest)
    labels,_ = audit.mixtures(names,weights)
    original = labels[:5565]+['consensus']
    assert len(labels)==10221
    for folder in ('calibration','final','outcomes'):
        (tmp_path/folder).mkdir()
    banks = {}
    primary = dict(sites={},protocol=210,nominee='consensus',grid=audit.GRID.tolist())
    expanded = dict(sites={},protocol=210,nominee='consensus',coefficients_sha256=digest)
    for site,count in sizes.items():
        donors = [f'{site}-synthetic{i}' for i in range(count)]
        rows = []
        bank = dict(methods=names,nominee='consensus',entries={})
        for donor in donors:
            ids = np.arange(n)
            source = tmp_path/'calibration'/(donor+'.npz')
            np.savez(source,ids=ids,reference_ids=np.arange(n,n+128))
            cdf = np.sort(rng.random((106,n,7,64),dtype=np.float32),axis=-1)
            bank['entries'][donor] = sha256(cdf).hexdigest()
            np.savez(tmp_path/'final'/source.name,cdf=cdf,ids=ids,names=names,source=sha256(source.read_bytes()).hexdigest())
            y = rng.integers(0,200,size=(n,7))
            np.savez(tmp_path/'outcomes'/source.name,ids=ids,y=y)
            # Use the primary midpoint scoring and distance identity to create
            # the fixture. The verifier uses the direct CDF calculation.
            raw = loss_table(cdf,y,len(names)-1)
            mean = dict(zip(original,np.r_[raw[:105],raw[106:],raw[105]],strict=True))
            for key,w in weights.items():
                a,b = key.split('+')
                d = 2*(mean[a]+mean[b])-4*mean[key]
                mean['uk:'+key] = (1-w)*mean[a]+w*mean[b]-w*(1-w)*d
            rows.append([mean[label] for label in labels])
        encoded = json.dumps(bank).encode()
        (tmp_path/(site+'_bank.json')).write_bytes(encoded)
        banks[site] = sha256(encoded).hexdigest()
        scores = np.array(rows)
        expected = envelope(scores,labels,len(labels)-1,draws,210,True,alpha=.05/(210*211),two_sites=True)
        primary['sites'][site] = dict(donors=donors,methods=original,scores=np.c_[scores[:,:5565],scores[:,-1]].tolist())
        expanded['sites'][site] = dict(donors=donors,added=labels[5565:-1],
                                       additional_scores=scores[:,5565:-1].tolist(),expanded=expected)
    (tmp_path/'authorized.json').write_text(json.dumps(dict(banks=banks)))
    source = tmp_path/'primary.json.gz'
    source.write_bytes(gzip.compress(json.dumps(primary).encode(),compresslevel=1))
    expanded['primary_sha256'] = sha256(source.read_bytes()).hexdigest()
    stress = tmp_path/'stress.json.gz'
    def replay():
        stress.write_bytes(gzip.compress(json.dumps(expanded).encode(),compresslevel=1))
        return audit.replay(tmp_path,source,stress,spec)
    report = replay()
    json.dumps(report,allow_nan=False)
    for site,record in report['sites'].items():
        assert record['expanded']['competitors']==10220
        assert record['expanded']['rank']==expanded['sites'][site]['expanded']['rank']
        assert record['max_weighted_error']<1e-12
    first = expanded['sites']['NIH']
    first['additional_scores'][0][0] += .0001
    with pytest.raises(AssertionError):
        replay()
    first['additional_scores'][0][0] -= .0001
    first['expanded']['interval97_5'][0] += .0001
    with pytest.raises(AssertionError):
        replay()
    first['expanded']['interval97_5'][0] -= .0001
    first['expanded']['rank'] += 1
    with pytest.raises(ValueError,match='rank'):
        replay()
    spec.write_bytes(spec.read_bytes()+b' ')
    with pytest.raises(ValueError,match='weights'):
        replay()
