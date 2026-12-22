import numpy as np
import pytest
from scripts import systems_anchor_issue as issue


def test_receiver_and_archive_hash_rejected_before_assay(tmp_path):
    with pytest.raises(ValueError,match='receiver'):
        issue.issue(None,None,None,None,'Wolfer')
    (tmp_path/'score_only').mkdir()
    (tmp_path/'score_only/GSE14987.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Wolfer'):
        issue.auxiliary(tmp_path,['TEST'])


def test_alignment_preserves_roster_and_unavailable():
    names = np.array(['B','A','OTHER'])
    values = np.array([[.4],[np.nan],[.3]])
    aligned = issue.match(names,values,['A','B','C'])
    np.testing.assert_array_equal(aligned,[np.nan,.4,np.nan])
    with pytest.raises(ValueError):
        issue.match(np.array(['B','A','B']),values,['A','B','C'])


def test_plan_and_roster():
    assert issue.digest(issue.REPO/issue.FILES[0])==issue.PLAN
    assert issue.LABELS=={'GSE33538':'Weizmann','GSE53405':'Weizmann','GSE69822':'Kiselev'}
    assert issue.NAMES[-1]=='anchor_transport'
    assert len(set(issue.NAMES))==12
