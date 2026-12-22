import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import systems_cd4_marginal_score as score


def test_retain_all_estimates_and_quarter_mixtures():
    with gzip.open(Path(__file__).parents[1]/'results/systems_cd4_hurdle_score_comparisons.json.gz') as f:
        last = json.load(f)
    labels,spec,groups = score.roster(last['methods'])
    assert len(labels)==len(spec)==len(set(labels))==50142
    assert [labels[i] for i in groups['previous'][1]]==last['labels']
    assert len(groups['full'][1])==50141
    assert len(groups['separate'][1])==49595
    assert all(182 not in spec[j][:2] for j in groups['separate'][1])
    assert len(groups['individuals'][1])==182
    assert len(groups['conventional_public'][1])==1001
    for name in score.NAMES[:-1]+['shared916','reliable920','feedback924','hurdle927']:
        assert groups[name]==(182,[labels.index(name)])
    raw = labels.index('distribution930/full')
    assert raw not in groups['raw_full'][1] and len(groups['raw_full'][1])==50141
    assert groups['raw_previous']==(raw,[labels.index('ordinal926/full')])


def test_control_designs_and_withheld_pairs():
    rng = np.random.default_rng(42)
    terms = rng.uniform(size=(25,6,3))
    old = rng.uniform(size=25)
    for mode in score.MODES:
        raw,cross = score.channels(terms,old,.3,mode)
        if mode=='absent':
            assert raw.shape==cross.shape==(25,0)
        elif mode=='rank':
            np.testing.assert_equal(raw[:,0],terms[:,-1,0]-.5)
            assert cross.shape==(25,0)
        else:
            y,p,s = terms[:,score.model.MODES.index(mode)].T
            np.testing.assert_equal(raw[:,0],y-.5)
            np.testing.assert_allclose(raw[:,1],p-p.mean())
            np.testing.assert_allclose(raw[:,2],s-s.mean())
            np.testing.assert_allclose(cross[:,:2],.3*raw[:,1:])
            np.testing.assert_allclose(cross[:,2:],raw[:,1:]*(y-old)[:,None])
    with pytest.raises(ValueError):
        score.learn({},*score.previous.split(1),{'Miami':np.zeros(1)})
