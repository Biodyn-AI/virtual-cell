"""Preserve original tests alongside newer historical comparisons and controls."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import repeat_evidence_progress as review


def test_replicated_and_exploratory_results_stay_separate():
    groups = review.series()
    assert len(groups['primary'])==len(groups['public'])==2
    assert all(r[3]<0 for r in groups['primary'])
    assert all(r[2]>0 for r in groups['public'])
    for key,n in [('full',6),('distribution',4),('growth',2),('citrate',3),('division',3),('dose',3)]:
        assert len(groups[key])==n and all(r[2]<=r[3] for r in groups[key])
    assert all(r[2]<=0<=r[3] for r in groups['retrained'])
    assert sum(r[2]>0 for r in groups['masked'])==4
    assert all(r[3]<0 for k in ('full','growth','citrate') for r in groups[k])
    assert all(r[2]>0 for r in groups['action'])
    assert all(r[2]<0<r[3] for r in groups['growth_public'])
    assert all(r[2]>0 for r in groups['matched'])
    limits = {r[0]:r[2] for r in groups['division']}
    assert limits['Clemson20']==pytest.approx(-20.59654,abs=.00001)


def test_separate_archive_and_all_tables(tmp_path):
    earlier=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-evidence-followup/review-through-377.zip')
    payload=review.build(earlier)
    review.verify(payload)
    with ZipFile(BytesIO(payload)) as archive:
        text=archive.read('index.html').decode()
        assert '112,302' in text and '2,852' in text and '33,024' in text
        assert '366' in text and 'pending' in text and '@@' not in text
        assert 'https://' not in text and '<script' not in text
        tables=list(csv.DictReader(archive.read('tables/index.csv').decode().splitlines()))
        assert {int(r['study']) for r in tables}==set(range(378,399))-{382}
        for row in tables:
            assert row['file'] in archive.namelist()
            if row['rows']:
                assert len(review.parse(archive.read(row['file'])))==int(row['rows'])
        assert archive.read('earlier/index.html')==ZipFile(earlier).read('index.html')
        assert b'99.375%' in archive.read('earlier/index.html')
    broken=tmp_path/'broken.zip'
    broken.write_bytes(earlier.read_bytes()[:-1])
    with pytest.raises(ValueError):
        review.build(broken)
