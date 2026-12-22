"""Source allowlist and reference integrity for all three 24 h programs."""
from pathlib import Path
import numpy as np
import pytest
from scripts import systems_reliability_issue as s


def test_access_is_limited_to_own_rna_and_frozen_knowledge():
    atlas = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses')
    dest = atlas/'trial'
    for name in ('Boston','EMBL','Turku'):
        paths = s.sources(atlas,name)
        verify = s.parent.protected(paths,dest)
        assert paths['rna'].name==name+'.npz'
        assert all('score_only' not in str(v) and '/reliability/' not in str(v) for v in paths.values())
        for path in paths.values():
            verify('open',(str(path),'r',0))
        for bad in (atlas/'score_only'/'truth.npz',atlas/'results'/'x.json',
                    paths['rna'].with_name('other.npz'),atlas/'protein.xlsx'):
            with pytest.raises(PermissionError):
                verify('open',(str(bad),'r',0))
    with pytest.raises(ValueError):
        s.sources(atlas,'unknown')


def test_require_matching_gene_and_group_axes():
    genes = np.array(['G','H'])
    flags = np.ones((2,4),bool)
    packet = dict(genes=genes,names=['gene','transcript','conserved','all'],flags=flags)
    np.testing.assert_array_equal(s.references(packet,genes),flags)
    with pytest.raises(ValueError):
        s.references(packet,genes[::-1])
    with pytest.raises(ValueError):
        s.references(dict(packet,names=packet['names'][::-1]),genes)
    flags[0,0] = False
    with pytest.raises(ValueError):
        s.references(packet,genes)


def test_validate_full_prior_before_combining():
    genes = np.array(['A','B'])
    valid = np.array([True,False])
    record = dict(genes=genes,valid=valid,minutes=[1440],names=['a','b'],predictions=np.eye(2))
    with pytest.raises(ValueError):
        s.estimates(record,genes,valid,2)
    record['predictions'][:,1] = 0.
    assert list(s.estimates(record,genes,valid,2))==['a','b']
    for change in (dict(minutes=[1]),dict(names=['a','a']),dict(valid=~valid)):
        with pytest.raises(ValueError):
            s.estimates(dict(record,**change),genes,valid,2)
