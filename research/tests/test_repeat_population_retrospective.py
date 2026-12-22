"""Known synthetic columns and donor draws for the retrospective score audit."""
import gzip
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pytest

from scripts import repeat_population_retrospective as audit


def panels():
    names = [f'method{i}' for i in range(119)]
    names[33:38] = ['tabdpt','tabicl','kumo','transfer_tabdpt','transfer_tabicl']
    names[64],names[95],names[96] = 'compact_0.001','depth_corrected','cytovi'
    uk = ['uk:'+a+'+'+b for a,b in combinations(names[:97],2)
          if (a,b)!=('compact_0.001','depth_corrected')]
    def expand(rivals,nominee):
        return rivals+['+'.join(p) for p in combinations(rivals,2)]+uk+[nominee]
    return expand(names,'population'),expand(names+['population']+[f'r{i}' for i in range(17)],'antibody')


def test_mapped_nesting_keeps_own_pairs_only_in_complete_field():
    old,now = panels()
    groups = audit.fields(old,now)
    assert groups['original']==old
    assert [len(g)-1 for g in groups.values()]==[11795,780,14108]
    assert all(v[-1]=='population' for v in groups.values())
    assert 'kumo+cytovi' in groups['conventional']
    assert 'cytovi+population' not in groups['original']
    assert 'antibody' in groups['complete'] and 'cytovi+population' in groups['complete']
    assert sum('population' in s.split('+') for s in groups['complete'][:-1])==136
    probe = np.arange(len(now))[None]
    aligned = audit.select(probe,now,groups['original'])
    assert [now[i] for i in aligned[0]]==old
    assert aligned[0,-1]==119 and aligned[0,119]==137


def test_reject_renamed_reordered_or_missing_rivals():
    old,now = panels()
    for i in (0,119,120,137,-5000,-4656,-1):
        changed = now.copy()
        changed[i],changed[i-1] = changed[i-1],changed[i]
        with pytest.raises(ValueError):
            audit.fields(old,changed)
    with pytest.raises(ValueError):
        audit.fields(old,now[:-1])
    with pytest.raises(ValueError):
        audit.fields(old,now[:-2]+[now[0],'antibody'])


def test_paired_resampling_reselects_winner_and_recomputes_omissions():
    values = np.array([[.25,.2,.3],[.35,.7,.25],[.5,.4,.4],[.18,.39,.2]])
    stats = audit.evaluate(values,['pair','other','population'],draws=1024)
    draws = np.random.default_rng(211).multinomial(4,[.25]*4,1024)
    estimate = draws@values/4
    best = estimate[:,:2].min(1)
    delta = best-estimate[:,2]
    for key,p in [('interval95',.025),('interval97_5',.0125),('interval99_375',.003125)]:
        np.testing.assert_allclose(stats[key],np.quantile(delta,[p,1-p]))
        np.testing.assert_allclose(stats['percent_uncertainty'][key],np.quantile(100*delta/best,[p,1-p]))
    assert stats['seed']==211 and stats['serial_alpha']==.05/(211*212)
    for i,gain in enumerate(stats['leave_one_gain']):
        mean = np.delete(values,i,axis=0).mean(0)
        assert gain==pytest.approx(mean[:2].min()-mean[-1])


def test_recovery_verifies_both_sealed_outputs(tmp_path):
    files = {'results/repeat_original_scores.json.gz':gzip.compress(b'{}'),
             'results/repeat_original_scores.csv':b'header\n'}
    for name,payload in files.items():
        (tmp_path/name.split('/')[-1]).write_bytes(payload)
    receipt = dict(outputs_sha256={k:sha256(v).hexdigest() for k,v in files.items()})
    (tmp_path/'repeat_original_recovery.json').write_text(json.dumps(receipt))
    assert audit.verify(tmp_path,'original')==receipt['outputs_sha256']
    for name,payload in files.items():
        path = tmp_path/name.split('/')[-1]
        path.write_bytes(payload+b'changed')
        with pytest.raises(ValueError):
            audit.verify(tmp_path,'original')
        path.write_bytes(payload)


def test_hcc_subset_must_match_by_participant_and_score():
    all_sites = (['one','two','three'],np.array([[.5,.7],[.25,.28],[.1,.2]]))
    subset = (['one','three'],all_sites[1][[0,2]])
    audit.overlap(subset,all_sites)
    with pytest.raises(ValueError):
        audit.overlap((['one','other'],subset[1]),all_sites)
    with pytest.raises(ValueError):
        audit.overlap((subset[0],subset[1][::-1]),all_sites)
