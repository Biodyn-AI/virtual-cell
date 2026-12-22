"""Audit the cross-task display independently of each study's own score verifier."""
from collections import Counter
import csv
import io
import pytest
from scripts import systems_round964 as report


def test_roster_and_units():
    rows = list(report.comparisons())
    assert Counter(r['study'] for r in rows)=={965:672,966:1974,967:140,968:1184,969:146,970:276,972:648}
    assert len({(r['study'],r['panel'],r['scope'],r['comparison'],r['draws'],r['schedule']) for r in rows})==len(rows)
    for r in rows:
        assert r['lower_gain']<=r['upper_gain']
        assert r['gain']==pytest.approx(r['best_rival_error']-r['nominee_error'],abs=1e-12)
    full = [r for r in rows if r['view']=='Full field']
    assert len(full)==6+2+3+2+3+6+6
    assert all(r['upper_gain']<0 for r in full)
    assert set(r['panel'] for r in full if r['study']==966)=={'Clemson20','Granada'}
    growth = next(r for r in full if r['panel']=='SRI')
    assert growth['gain']==pytest.approx(-.06546439,abs=1e-8)
    public = [r for r in rows if r['view']=='Public benchmarks']
    assert len(public)==20 and all(r['lower_gain']>0 for r in public)


def test_sampling_is_separate_from_primary():
    rows = list(report.comparisons())
    training = [r for r in rows if r['view']=='Sampling effect']
    assert len(training)==24
    assert {r['nominee'] for r in training}=={'mixtures964/shift','resampling971/shift'}
    assert sum(r['lower_gain']>0 for r in training)==20
    assert all(r['gain_percent']>0 for r in training)
    previous = next(r for r in rows if r['comparison']=='previous/gradient970/ridge')
    assert previous['nominee']=='gradient970/ridge'
    page = report.render(rows)
    assert 'https://' not in page and 'DATA_ROWS' not in page
    assert '<script>' in page and 'Full field' in page
    assert len(list(csv.DictReader(io.StringIO(report.table(rows)))))==len(rows)
