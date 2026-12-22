import hashlib
import pytest
from scripts.acquire1079 import auxiliary, validate, split_key


def test_sealed_programs_are_never_requested():
    for key in ['McFarlandTsherniak2020.h5ad','SrivatsanTrapnell2020_sciplex2.h5ad',
                'other.h5ad','AissaBenevolenskaya2021.h5ad.copy','../x.h5ad']:
        assert not auxiliary(key)
    assert auxiliary('PapalexiSatija2021_eccite_RNA.h5ad')


def test_validation_rejects_bad_download(tmp_path):
    p=tmp_path/'download'
    p.write_bytes(b'foo')
    digest=hashlib.sha256(b'foo').hexdigest()
    assert validate(p,3,'sha256:'+digest)==digest
    with pytest.raises(ValueError):
        validate(p,4,'sha256:'+digest)
    with pytest.raises(ValueError):
        validate(p,3,'md5:'+'0'*32)


def test_group_by_study_not_file():
    assert split_key('PapalexiSatija2021_eccite_arrayed_RNA.h5ad')==split_key('PapalexiSatija2021_eccite_protein.h5ad')
    assert split_key('TianKampmann2019_iPSC.h5ad')==split_key('TianKampmann2021_CRISPRi.h5ad')
