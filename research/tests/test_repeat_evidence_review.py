"""The offline review must keep denominators, directions and evidence status intact."""
import csv
from io import BytesIO
from pathlib import Path
import pytest
from zipfile import ZipFile
from scripts import repeat_evidence_review as review


def test_scope_and_order():
    rows = review.read_rows('percentile_confirmation', 'scores.csv')
    all_models = review.select(rows, endpoint='field')
    public = review.select(rows, endpoint='public_combined')
    assert {r['site'] for r in all_models} == {'UCSF', 'NIH'}
    assert all(int(r['competitors']) == 112302 and float(r['upper_pct_97_5']) < 0 for r in all_models)
    assert all(int(r['competitors']) == 2852 and float(r['lower_pct_97_5']) > 0 for r in public)
    assert review.select(rows, endpoint='field', site='NIH') == [all_models[1]]
    with pytest.raises(ValueError):
        review.select(rows, endpoint='omitted')
    assert review.style(-1., 1.) == 'uncertain'
    assert review.style(-2., -.01) == 'loss'
    assert review.style(.1, 1.) == 'advantage'


def test_table_integrity_and_offline_links():
    earlier = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-17-confirmation-summary/virtual-cell-review.zip')
    payload = review.build(earlier)
    review.verify(payload)
    with ZipFile(BytesIO(payload)) as archive:
        text = archive.read('index.html').decode()
        assert '112,302' in text and '2,852' in text and 'post hoc' in text.lower()
        assert 'https://' not in text and '<script' not in text and 'file:' not in text
        meta = list(csv.DictReader(archive.read('tables/index.csv').decode().splitlines()))
        assert {int(r['study']) for r in meta}.issuperset(range(336,352))
        for r in meta:
            assert r['file'] in archive.namelist()
    with pytest.raises((ValueError, AssertionError)):
        review.verify(payload, expected='0'*64)
