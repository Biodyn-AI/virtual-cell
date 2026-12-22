"""Cross-check the full competition, the prior roster and the offline archive."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import repeat_evidence_adaptation as review


def test_reselected_full_field_and_earlier_comparison():
    groups=review.series()
    assert [len(groups[k]) for k in ('primary','public','growth','citrate','division','distribution','rank','states')]==[2,2,2,3,3,4,6,6]
    assert all(r[3]<0 for r in groups['primary']+groups['distribution'])
    assert all(r[2]>0 for r in groups['public']+groups['restricted'])
    assert all(r[1]<0 for r in groups['states']+groups['rank']+groups['citrate']+groups['division']+groups['growth'])
    assert [r[0] for r in groups['states'] if r[3]<0]==['Stanford','Miami','CAVA']
    assert [r[0] for r in groups['earlier'] if r[2]>0]==['Melbourne','CAVA']
    assert all(r[1]>0 for r in groups['earlier'])
    assert groups['states'][1][1]==pytest.approx(-.0044979282)
    assert groups['earlier'][4][1]==pytest.approx(.15136,abs=5.e-6)
    assert groups['growth'][1][1]==pytest.approx(-.43196933)
    assert groups['division'][0][1]==pytest.approx(-479.04,abs=.005)
    assert groups['division'][1][2]==pytest.approx(-236.46,abs=.005)
    assert groups['citrate'][0][1]==pytest.approx(-.18607729)
    assert groups['rank'][4][1]==pytest.approx(-.9955,abs=.00005)


def test_archive_is_self_contained_and_includes_signed_previous_packet():
    earlier=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-evidence-joint-review/review-joint.zip')
    payload=review.build(earlier)
    review.verify(payload)
    with ZipFile(BytesIO(payload)) as archive, ZipFile(earlier) as previous:
        html=archive.read('index.html').decode()
        assert '112,302' in html and '2,852' in html and '56,940' in html and '47,973' not in html
        assert '−479.0 [' in html and '−479.0%' not in html
        assert 'https://' not in html and '<script' not in html and '@@' not in html
        assert '−0.0045%' in html and '+0.1514%' in html
        index=review.parse(archive.read('tables/index.csv'))
        assert {int(r['study']) for r in index}==set(review.STUDIES)
        assert set(review.STUDIES)=={446,451,452,453,454,455,456,457,458,459,460,461,462,463,464,
                                    465,466,467,468,469,470,472,473,475,477,479}
        for row in index:
            raw=archive.read(row['file'])
            assert review.sha256(raw).hexdigest()==row['sha256']
            if row['rows']:
                assert len(review.parse(raw))==int(row['rows'])
        for name in previous.namelist():
            assert archive.read('earlier/'+name)==previous.read(name)
