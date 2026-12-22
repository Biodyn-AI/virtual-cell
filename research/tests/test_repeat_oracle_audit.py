"""Small score banks where donor-specific and cohort-wide winners differ."""
import gzip
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts import repeat_oracle_audit as audit


def test_select_donor_minimum_from_original_names_only():
    # The archived conventional roster is not the first contiguous block of columns.
    names = ['a','network','population','a+population','new','cytovi','a+cytovi','uk:a+network']
    groups = {'conventional':['a','cytovi','a+cytovi'],
              'original':['a','network','cytovi','a+cytovi','uk:a+network']}
    loss = np.array([[8,3,4,1,1,6,5,4],[5,7,5,1,1,8,7,6],[9,9,3,1,1,4,6,2.]])
    paired = audit.oracle(loss,names,groups)
    np.testing.assert_array_equal(paired,[[4,5,3],[5,5,5],[3,4,2]])
    for invalid in ['population','a+population','uk:population+a','absent']:
        with pytest.raises(ValueError):
            audit.oracle(loss,names,dict(groups,original=[invalid]))


def test_stratified_pooled_ratio_of_means_and_sensitivity_exclusion():
    paired = {'A':np.array([[2,4,1],[9,9,8.]]),'B':np.array([[2,8,6],[1,4,1],[2,4,3.]]),
              'HCC_all':np.array([[999.,1,1],[999.,1,1]])}
    draws = 1024
    stats = audit.summarize(paired,draws)
    pooled = stats['primary_pooled']
    assert pooled['donors']==5 and stats['HCC_all']['donors']==2
    assert pooled['conventional']['wins']==4 and pooled['conventional']['ties']==1
    assert pooled['original']['wins']==2 and pooled['original']['ties']==1
    assert pooled['conventional']['percent']==pytest.approx(100*(1-16/29))
    # Rebuild the bootstrap by expanding the sampled participant counts into rows.
    rng = np.random.default_rng(audit.SEED)
    sums = np.zeros((draws,3))
    for site in ('A','B'):
        n = len(paired[site])
        counts = rng.multinomial(n,[1/n]*n,size=draws)
        for i,row in enumerate(counts):
            sums[i] += np.repeat(paired[site],row,axis=0).sum(axis=0)
    np.testing.assert_allclose(pooled['original']['interval95'],
                               np.quantile((sums[:,2]-sums[:,0])/5,[.025,.975]))
    np.testing.assert_allclose(pooled['conventional']['percent97_5'],
                               np.quantile(100*(1-sums[:,0]/sums[:,1]),[.0125,.9875]))


def test_stream_only_donor_scores_and_verify_digest(tmp_path):
    path = tmp_path/'scores.json.gz'
    one = {'methods':['a','population'],'scores':[[2,1],[5,4]],'donors':['x','y'],
           'marker_scores':[[[99]]], 'primary':{'scores':[[0]]}}
    path.write_bytes(gzip.compress(json.dumps({'sites':{'A':one}}).encode()))
    digest = sha256(path.read_bytes()).hexdigest()
    roster,names,loss = audit.read(path,digest,{'A':2})['A']
    assert names==one['methods'] and roster==one['donors']
    np.testing.assert_array_equal(loss,one['scores'])
    with pytest.raises(ValueError):
        audit.read(path,'0'*64,{'A':2})
    with pytest.raises(ValueError):
        audit.read(path,digest,{'A':3})
