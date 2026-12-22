"""Audit signed scores, comparator labels and offline portability."""
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts import repeat_evidence_reliability as review


def test_repeated_vs_historical_and_interval_units():
    groups = review.series()
    assert [len(groups[k]) for k in ('primary','public','growth','warning','citrate','division','distribution','rank','states')]==[2,2,2,2,3,3,4,6,6]
    assert all(r[3]<0 for r in groups['primary']+groups['states']+groups['distribution'])
    assert all(r[2]>0 for r in groups['public']+groups['restricted'])
    assert sum(r[1]>0 for r in groups['personal'])==2
    assert sum(r[2]>0 for r in groups['personal'])==0
    assert groups['rank'][4][1]==pytest.approx(-.8577880164)
    assert groups['warning'][0][1]==pytest.approx(-5.8605400315)
    assert groups['division'][0][1]==pytest.approx(-141.19969235)
    assert groups['division'][0][3]==pytest.approx(-9.45589562)
    assert groups['citrate'][1][1]>groups['citrate'][1][3]


def test_frozen_review_is_nested_and_all_evidence_links_resolve():
    earlier=Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-evidence-transfer/review-transfer.zip')
    payload=review.build(earlier)
    review.verify(payload)
    with ZipFile(BytesIO(payload)) as archive:
        text=archive.read('index.html').decode()
        assert '112,302' in text and '2,852' in text and '33,024' in text
        assert 'millionths' in text and '−141.2 [' in text and '−141.2%' not in text
        assert 'https://' not in text and '<script' not in text and '@@' not in text
        tables=list(csv.DictReader(archive.read('tables/index.csv').decode().splitlines()))
        assert {int(r['study']) for r in tables}==set(review.STUDIES)
        assert {425,428,430,431,432,437,439,445,447,448,449,450}<=set(review.STUDIES)
        for row in tables:
            assert row['file'] in archive.namelist()
            if row['rows']:
                assert len(review.parse(archive.read(row['file'])))==int(row['rows'])
        assert archive.read('earlier/index.html')==ZipFile(earlier).read('index.html')
