"""Protocol invariants for the two independent RNA redistribution experiments."""
from pathlib import Path
import numpy as np
import pytest

from scripts import systems_redistribution_external_predictions as issue


def roster():
    return dict(study=811,synthetic=False,lock='f'*64,locks={'812':'1'*64,'813':'2'*64},
                files={s+'.npz':'a'*64 for s in issue.SITES['drug']})


def test_order_and_experiment_roles():
    assert issue.PRIMARY=='four_adjustment' and issue.SECONDARY=='profile_average'
    assert len(set(issue.METHODS))==len(issue.METHODS)==196
    assert issue.METHODS[184:189]==['profile_average','equal_thirds','swap_regional',
                                    'swap_convex','conditional_adjustment']
    assert len(issue.panels('drug'))==6 and len(issue.panels('state'))==4
    assert issue.panels('drug')['NYU_sensitivity']==('NYU',2,1.)
    assert issue.sha(Path(issue.PLAN))==issue.PIN


def test_reject_incomplete_or_wrong_acquisition():
    issue.validate('drug',roster(),'1'*64,'2'*64,'f'*64)
    for k,v in [('study',814),('synthetic',True),('lock','e'*64),('files',{}),('locks',{})]:
        with pytest.raises(ValueError):
            issue.validate('drug',dict(roster(),**{k:v}),'1'*64,'2'*64,'f'*64)
    with pytest.raises(ValueError):
        issue.validate('state',roster(),'1'*64,'2'*64,'f'*64)


@pytest.mark.parametrize('r',[2,3])
def test_cover_all_fractions_without_filtering(r):
    n = 10000
    axis = np.arange(n)
    chrom = np.arange(n)%22
    raw = np.ones((n,2,2,r))
    raw[:5000] = 0
    issue.check(axis,chrom,raw,r)
    for args in [(axis[1:],chrom[1:],raw[1:],r),(axis,chrom%18,raw,r),(axis[::-1],chrom,raw,r),
                 (axis,chrom,raw,5-r),(axis,chrom,raw*.1,r),(axis,chrom,-raw,r)]:
        with pytest.raises(ValueError):
            issue.check(*args)


def test_mixtures_are_registered_and_preserve_every_other_row():
    rng = np.random.default_rng(812)
    prior = rng.normal(size=(185,24,3))
    added = rng.normal(size=(8,24,3))
    bank = dict(zip(issue.METHODS,prior))
    p,c,m = [bank[n] for n in ('profile_median','regional_core','regional_mixed')]
    prior[184] = .5*p+.25*(c+m)
    joined = issue.expand(prior,added)
    np.testing.assert_equal(joined[:185],prior)
    np.testing.assert_equal(joined[188:],added)
    np.testing.assert_allclose(joined[185],(p+c+m)/3)
    np.testing.assert_allclose(joined[186],.5*p+.25*(bank['regional']+m))
    np.testing.assert_allclose(joined[187],.5*p+.25*(bank['regional_convex']+m))
    prior[184,3,2] += .2
    with pytest.raises(AssertionError):
        issue.expand(prior,added)


def test_changed_hash_does_not_open_an_assay(tmp_path):
    (tmp_path/'plan.md').write_text('unknown')
    with pytest.raises(ValueError):
        issue.preflight(tmp_path,'0'*64)


def test_no_extra_experiment_names():
    with pytest.raises(ValueError):
        issue.panels('wrong')


@pytest.mark.parametrize('experiment',['drug','state'])
def test_joint_receipts_reject_modified_panel(tmp_path,experiment):
    root = tmp_path.resolve()
    signature = dict(study=812,experiment=experiment,synthetic=True,acquisition='a'*64,lock='f'*64,
                     methods=issue.METHODS,nominee=issue.PRIMARY,secondary=issue.SECONDARY)
    for name,(_,r,_) in issue.panels(experiment).items():
        folder = root/name
        folder.mkdir()
        bank = np.zeros((196,50,r))
        with (folder/'forecasts.npz').open('xb') as f:
            np.savez_compressed(f,common=np.arange(50),labels=issue.METHODS,predictions=bank)
        issue.write(folder/'issued.json',dict(signature,panel=name,files=issue.inventory(folder)))
    pin = issue.join(root,signature)
    joint = issue.receipt(root/'issued.json',pin)
    assert set(joint['panels'])==set(issue.panels(experiment))
    assert set(joint['files'])=={k+'/forecasts.npz' for k in joint['panels']}
    with (folder/'forecasts.npz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError,match='Altered inventory member'):
        issue.join(root,signature)
