"""Verify the decisions, units, archived evidence chain and offline tables."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts import repeat_evidence_transfer as report


def test_separate_competition_and_measurement_scales():
    groups = report.series()
    assert [len(groups[k]) for k in ('primary','public','growth','warning','citrate','division','distribution','rank')]==[2,2,2,2,3,3,4,6]
    assert all(r[3]<0 for r in groups['primary'])
    assert all(r[2]>0 for r in groups['public']+groups['kernel'])
    assert all(r[3]<0 for r in groups['rank']+groups['warning']+groups['citrate'])
    assert groups['warning'][0][1]==pytest.approx(-1.250964545)
    assert groups['division'][0][1]==pytest.approx(-432.507338)
    assert groups['division'][0][3]==pytest.approx(-308.75419266)
    assert len(groups['viability'])==2


def test_nested_offline_package_retains_frozen_scores_and_uses_verified_inputs():
    earlier=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-evidence-progress/review-through-398.zip')
    payload=report.build(earlier)
    report.verify(payload)
    with ZipFile(BytesIO(payload)) as archive:
        text=archive.read('index.html').decode()
        assert '112,302' in text and '2,852' in text and '33,024' in text
        assert 'millionths' in text and '−432.5 [' in text and '−432.5%' not in text
        assert 'https://' not in text and '<script' not in text and '@@' not in text
        tables=list(csv.DictReader(archive.read('tables/index.csv').decode().splitlines()))
        assert {int(r['study']) for r in tables}==set(report.STUDIES)
        assert {366,419,421,422,423,424,429,434}<=set(report.STUDIES)
        for row in tables:
            assert row['file'] in archive.namelist()
            if row['rows']:
                assert len(report.parse(archive.read(row['file'])))==int(row['rows'])
        assert archive.read('earlier/index.html')==ZipFile(earlier).read('index.html')
