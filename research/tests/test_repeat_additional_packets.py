"""Only synthetic releases with negative sentinels in off-split measurements."""
import json
import shutil

import numpy as np
import pytest

from scripts import repeat_additional_packets as reader
from test_repeat_additional_audit import review, setup_packets


def prepared(tmp_path,monkeypatch,release):
    sources,expected = setup_packets(tmp_path,monkeypatch,release)
    root = tmp_path/'pipeline'
    root.mkdir()
    for name in ('design','design.json','design_verified.json','design.sha256','matrix.sha256'):
        path = expected/name
        if path.is_file():
            shutil.copyfile(path,root/name)
        else:
            shutil.copytree(path,root/name)
    monkeypatch.setattr(reader,'inventory',review.inventory)
    monkeypatch.setattr(reader,'MINIMUM',2)
    return sources,expected,root


@pytest.mark.parametrize('release',[False,True])
def test_separate_projections_match_independent_selection(tmp_path,monkeypatch,release):
    sources,expected,root = prepared(tmp_path,monkeypatch,release)
    for site in reader.SITES:
        reader.extract(sources,root,site)
        roster = json.loads((root/(site+'.json')).read_bytes())
        assert roster['eligible']==2
        assert len({x['source_key'] for x in roster['donors'].values()})==2
        assert all(x['eligible'] in (896,897) for x in roster['donors'].values())
    assert not (root/'outcomes').exists()
    if release:
        for f in ('Miami_bank.json','Melbourne_bank.json','authorized.json'):
            shutil.copyfile(expected/f,root/f)
        for site in reader.SITES:
            reader.extract(sources,root,site,outcomes=True)
    for group in (['calibration','outcomes'] if release else ['calibration']):
        for path in (expected/group).glob('*.npz'):
            with np.load(path) as a,np.load(root/group/path.name) as b:
                assert a.files and set(a.files)==set(b.files)
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k])
    report = review.audit(sources,root,outcomes=release)
    assert report['Melbourne']['query_values']==release*2*768*6


def test_missing_or_changed_other_site_blocks_projection(tmp_path,monkeypatch):
    sources,expected,root = prepared(tmp_path,monkeypatch,True)
    for site in reader.SITES:
        reader.extract(sources,root,site)
    for f in ('Miami_bank.json','Melbourne_bank.json','authorized.json'):
        shutil.copyfile(expected/f,root/f)
    (root/'Melbourne_bank.json').write_text('{}')
    monkeypatch.setattr(reader,'project',lambda *a:pytest.fail('Unapproved projection'))
    with pytest.raises(ValueError):
        reader.extract(sources,root,'Miami',outcomes=True)


def test_manifest_change_and_small_site_fail_closed(tmp_path,monkeypatch):
    sources,_,root = prepared(tmp_path,monkeypatch,False)
    monkeypatch.setattr(reader,'MINIMUM',3)
    with pytest.raises(ValueError,match='Insufficient'):
        reader.extract(sources,root,'Miami')
    (root/'matrix.sha256').write_text('')
    with pytest.raises(ValueError,match='manifest'):
        reader.extract(sources,root,'Melbourne')
    assert not (root/'calibration').exists()
