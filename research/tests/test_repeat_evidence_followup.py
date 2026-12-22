"""Preserve original tests alongside later historical comparisons."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import repeat_evidence_followup as review


def test_separate_fields_and_other_tasks():
    groups = review.series()
    assert [len(g) for g in groups.values()]==[2,2,6,6,6,4,4,2,3,3,3]
    assert all(r[3]<0 for r in groups['primary'])
    assert all(r[2]>0 for r in groups['public'])
    assert all(r[1]<0 for r in groups['full'])
    assert sum(r[2]>0 for r in groups['earlier'])==3
    assert sum(r[2]>0 for r in groups['ablation'])==3
    assert all(r[3]<0 for r in groups['distribution'])
    assert sum(r[2]>0 for r in groups['previous'])==3
    for task in ('growth','citrate','division','dose'):
        assert all(r[1]<0 and r[2]<=r[3] for r in groups[task])


def test_offline_roundtrip(tmp_path):
    earlier=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-evidence-update/review-through-351.zip')
    payload=review.build(earlier)
    review.verify(payload)
    with ZipFile(BytesIO(payload)) as archive:
        text=archive.read('index.html').decode()
        assert '112,302' in text and '2,852' in text and '4,347' in text
        assert '366' in text and 'pending' in text and '@@' not in text
        assert 'https://' not in text and '<script' not in text
        tables=list(csv.DictReader(archive.read('tables/index.csv').decode().splitlines()))
        assert {int(r['study']) for r in tables}==set(range(352,378))-{366}
        for row in tables:
            assert row['file'] in archive.namelist()
        assert archive.read('earlier/index.html')==ZipFile(earlier).read('index.html')
        assert b'99.375%' in archive.read('earlier/index.html')
    broken=tmp_path/'broken.zip'
    broken.write_bytes(earlier.read_bytes()[:-1])
    with pytest.raises(ValueError):
        review.build(broken)
