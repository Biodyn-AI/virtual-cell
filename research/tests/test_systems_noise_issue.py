"""Synthetic source-access guards. No assay archive access."""
from pathlib import Path
import numpy as np
import pytest

from scripts import systems_noise_issue as issue


def test_held_kiselev_must_never_invoke_file_read(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Forbidden file access')
    monkeypatch.setattr(Path,'open',forbidden)
    assert issue.source_counts(Path('absent'),Path('absent'),['A'],'Kiselev') is None
    with pytest.raises(ValueError):
        issue.source_counts(Path('absent'),Path('absent'),['A'],'unknown')


def test_misordered_assay_or_altered_exposures_rejected():
    raw=np.array([[[4,4,4],[8,8,8],[12,12,12]],[[0,0,0],[2,2,2],[6,6,6]]])
    factors=np.ones((3,3))
    truth=np.array([[1.,np.log2(3.)],[np.nan,np.nan]])
    issue.validate_counts(raw,factors,truth)
    with pytest.raises(ValueError):
        issue.validate_counts(raw,factors,truth[::-1])
    factors[1,:]=1.01
    with pytest.raises(ValueError):
        issue.validate_counts(raw,factors,truth)
