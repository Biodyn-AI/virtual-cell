"""Synthetic cross-chromosome checks for both HaCaT laboratories."""
import numpy as np
import pytest
from scripts import systems_hacat_predictions as issue


def example(key):
    fold = np.arange(24)%4
    train = ~np.isin(fold,list(map(int,key)))
    old = np.where(train[:,None],np.arange(17),np.nan)
    axes = dict(genes=np.arange(24),chromosome=fold+4,fold=fold)
    obs = np.where(train,np.arange(24)+100.,np.nan)
    obs[6] = np.nan
    block = dict(**axes,y=obs)
    if len(key)==1:
        block['calibration'] = obs+.01
    return axes,train,old,block


@pytest.mark.parametrize('key',issue.PAIRS+issue.OUTER)
def test_one_clock_replaced_and_folds_fully_hidden(key):
    axes,train,old,block = example(key)
    new,validation = issue.insert(axes,train,old,block,key)
    np.testing.assert_equal(new[:,15],block['y'])
    rest = np.arange(17)!=15
    np.testing.assert_equal(new[:,rest],old[:,rest])
    assert np.isnan(new[~train]).all()
    if key in issue.OUTER:
        np.testing.assert_equal(validation[:,15],block['calibration'][train])
        np.testing.assert_equal(validation[:,rest],old[train][:,rest])
    else:
        assert validation is None


@pytest.mark.parametrize('wrong',['fold','genes','chromosome','y','calibration','auxiliary','missing'])
def test_fails_closed_on_leak_or_axis_shift(wrong):
    axes,train,old,block = example('0')
    if wrong=='auxiliary':
        old[0,14] = 50
    elif wrong=='missing':
        block['calibration'][6] = 0.
    else:
        block[wrong] = block[wrong].copy()
        block[wrong][0] = 100
    with pytest.raises((AssertionError,ValueError)):
        issue.insert(axes,train,old,block,'0')


def predictions(fold,key):
    ids = np.flatnonzero(np.isin(fold,list(map(int,key))))
    shape = (len(issue.BASE),len(ids),17) if len(key)==2 else (83,len(ids))
    raw = ids[:,None] if len(key)==2 else ids
    return dict(ids=ids,log2_change=np.broadcast_to(raw,shape).astype(float))


def test_pairs_never_supply_outer_rows():
    fold = np.arange(40)%4
    for outer in range(4):
        pairs = {k:predictions(fold,k) for k in issue.PAIRS if str(outer) in k}
        for v in issue.crossfit(fold,outer,pairs).values():
            np.testing.assert_equal(v[:,15],np.flatnonzero(fold!=outer))
        extra = next(k for k in issue.PAIRS if k not in pairs)
        with pytest.raises(ValueError):
            issue.crossfit(fold,outer,{**pairs,extra:predictions(fold,extra)})
        pairs.pop(next(iter(pairs)))
        with pytest.raises(ValueError):
            issue.crossfit(fold,outer,pairs)


def test_merge_refuses_duplicate_and_permuted_gene_ids():
    fold = np.arange(40)%4
    parts = {k:predictions(fold,k) for k in issue.OUTER}
    np.testing.assert_equal(issue.merge(fold,parts),np.tile(np.arange(40),(83,1)))
    parts['1']['ids'] = parts['1']['ids'][::-1]
    with pytest.raises(ValueError):
        issue.merge(fold,parts)
    parts['1'] = parts['0']
    with pytest.raises(ValueError):
        issue.merge(fold,parts)


def test_native_calibration_order_and_correct_clock():
    rng = np.random.default_rng(7)
    base = {k:rng.normal(size=(5,17)) for k in issue.BASE}
    cross = {k:rng.normal(size=(64,17)) for k in issue.BASE}
    pred,weights,gaps = issue.calibrate(base,cross,rng.normal(size=(64,17)))
    assert pred.shape==(83,5) and np.isfinite(pred).all()
    assert len(weights)==len(gaps) and issue.NOMINEE in weights
    for i,name in enumerate(issue.REFITS):
        if name.split('.')[1] in base:
            np.testing.assert_equal(pred[i],base[name.split('.')[1]][:,15])
    assert len(issue.NAMES)==len(set(issue.NAMES))==185
    assert issue.NAMES[102:]==issue.REFITS


def test_access_is_scoped_to_one_lab_and_one_training_packet(tmp_path):
    for lab in issue.SITES:
        for key in (*issue.PAIRS,*issue.OUTER,'join'):
            paths = issue.allowed(tmp_path,lab,key)
            relevant = [p.name for p in paths if 'hacat-split' in str(p) and p.suffix=='.npz']
            assert relevant==([] if key=='join' else [lab+key+'.npz'])
            assert all('_test.npz' not in p.name for p in paths)
    for invalid in [('Nanyang','10'),('Emory','test'),('both','1')]:
        with pytest.raises(ValueError):
            issue.allowed(tmp_path,*invalid)
