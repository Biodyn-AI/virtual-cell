from scripts import systems_instrument_issue as issue
import pytest


def test_fail_closed_inputs(tmp_path):
    with pytest.raises(ValueError,match='reference'):
        (tmp_path/'SHA256SUMS').write_text('altered')
        issue.reference_tables(tmp_path)
    for lab in ['Wolfer','Kiselev']:
        with pytest.raises(ValueError,match='training'):
            issue.issue(None,None,None,lab,None,tmp_path)
    with pytest.raises(ValueError,match='training'):
        issue.issue(None,None,None,'Weizmann',None,None)


def test_approved_names_only():
    assert set(issue.REFERENCE)=={'GPL6244','GPL5188_MU','RNAseq'}
    assert issue.digest(issue.REPO/issue.FILES[0])==issue.PLAN
    assert issue.NAMES[-1]=='instrument' and len(set(issue.NAMES))==15
