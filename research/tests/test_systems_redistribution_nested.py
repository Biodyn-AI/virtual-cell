from pathlib import Path
import numpy as np
import pytest

from scripts import systems_redistribution_nested as nested


def fixture(r=3):
    chromosome = np.repeat(np.arange(24), 6)
    groups = nested.split.split_axis(chromosome)
    counts = np.random.default_rng(804).poisson(16., (len(groups),2,2,r))
    return counts, chromosome, groups


@pytest.mark.parametrize('r', [2,3,4])
def test_one_training_block_direct_labels(r):
    raw, chrom, groups = fixture(r)
    for k in range(4):
        packet, test, parts, inputs = nested.partition(raw, chrom, groups, k, .1)
        train = np.flatnonzero(groups==k)
        np.testing.assert_equal(train, packet['indices'])
        np.testing.assert_equal(np.flatnonzero(groups!=k), test)
        assert set(parts)==set(range(4))
        for c in np.unique(chrom[train]):
            assert len(set(parts[chrom[train]==c]))==1
        median = np.median(raw[train],axis=0)
        levels = np.log2(1+raw[train]/(.1*median))
        delta = levels[:,1]-levels[:,0]
        for j in range(r):
            wanted = (delta[:,1]-delta[:,0])[:,np.arange(r)!=j].mean(1)
            np.testing.assert_allclose(packet['labels']['y'][:,j], wanted, atol=1e-14)
            pair = np.log2(1+raw[test,0,:,j]/(.1*median[0,:,j]))-np.log2(11)
            np.testing.assert_allclose(inputs[:,j,:2], pair)


def test_one_pair_per_held_query_even_when_counts_are_zero():
    raw, chrom, groups = fixture()
    raw[groups==0,0,:,0] = 0
    packet, test, parts, inputs = nested.partition(raw,chrom,groups,1,1.)
    raw[groups!=1,1] += 4000
    raw[groups!=1,0,:,1:] += 25
    after = nested.partition(raw,chrom,groups,1,1.)
    np.testing.assert_equal(after[0],packet)
    np.testing.assert_equal(after[1],test)
    np.testing.assert_equal(after[2],parts)
    np.testing.assert_equal(after[3][:,0],inputs[:,0])
    assert np.any(after[3][:,1:]!=inputs[:,1:])
    assert not inputs[groups[test]==0,0,3:5].any()


@pytest.mark.parametrize('problem', ['group','chromosome','negative','empty','scale','reps'])
def test_bad_partition(problem):
    raw, chrom, groups = fixture()
    if problem=='group':
        groups[0] = (groups[0]+1)%4
    if problem=='chromosome':
        chrom = chrom[::-1]
    if problem=='negative':
        raw[1,0,0,1] = -1
    if problem=='empty':
        raw[:,1,0,1] = 0
    if problem=='reps':
        raw = raw[:,:,:,:1]
    with pytest.raises(ValueError):
        nested.partition(raw,chrom,groups,0,.2 if problem=='scale' else .1)


def test_changed_digest_rejected_before_use(tmp_path):
    path = tmp_path/'input.npz'
    np.savez(path,common=np.arange(4),raw=fixture()[0][:4])
    with pytest.raises(ValueError):
        nested.read(path,'0'*64)


def test_plan_and_sites():
    assert nested.sha(Path(nested.PLAN)) == nested.PLAN_PIN
    assert len(nested.PANELS)==12
    assert len(nested.LABELS)==len(set(nested.LABELS))==21
