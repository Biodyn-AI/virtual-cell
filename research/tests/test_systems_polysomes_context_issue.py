import numpy as np
import pytest

from scripts import systems_polysomes_context_issue as study


def test_rehearsal_never_reads_targets():
    prior=dict(genes=np.array(['a','b','c','d']),chromosome=np.arange(4).astype(str),common=np.ones(4,bool))
    first=study.synthetic(prior)
    second=study.synthetic(prior)
    assert first['levels'].shape==(4,4,2,2)
    assert first['features'].shape==(4,4,6)
    np.testing.assert_array_equal(first['levels'],second['levels'])
    assert str(first['site'])=='Synthetic'


def test_pack_excludes_answers_and_fails_on_incomplete_or_duplicate_values(tmp_path):
    priors=dict(genes=np.array(['a','b','c','d']),chromosome=np.arange(4).astype(str),
                common=np.array([True,True,False,True]),external={'688.zero':np.zeros(4)})
    forecasts={'integrated':np.ones((3,4))}
    path=tmp_path/'forecasts.npz'
    study.save(path,priors,'common',forecasts,4)
    with np.load(path) as output:
        assert set(output.files)=={'indices','genes','chromosome','names','predictions'}
        assert output['names'].tolist()==['688.zero','integrated']
        np.testing.assert_array_equal(output['predictions'][1],forecasts['integrated'])
        assert output['genes'].tolist()==['a','b','d']
    with pytest.raises(ValueError):
        study.save(tmp_path/'bad.npz',priors,'common',{'688.zero':np.ones((3,4))},4)
    with pytest.raises(ValueError):
        study.save(tmp_path/'bad.npz',priors,'common',{'a':np.full((3,4),np.inf)},4)
    with pytest.raises(FileExistsError):
        study.save(path,priors,'common',forecasts,4)


def test_wrong_assay_identity_fails_before_fit():
    expected=dict(genes=np.array(['a','b']),chromosome=np.array(['1','2']),common=np.ones(2,bool),
                  trento=np.ones(2,bool),brown=np.ones(2,bool))
    packet=dict(expected,site='Brown',features=np.zeros((2,3,6)),levels=np.zeros((2,3,2,2)))
    with pytest.raises(ValueError):
        study.validate(packet,expected,'Trento')
    with pytest.raises(ValueError):
        study.validate(dict(packet,chromosome=np.array(['2','1'])),expected,'Brown')
